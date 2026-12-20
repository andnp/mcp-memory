from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any, Callable, cast

from searchkernel.indexing.embedding_cache import SQLiteEmbeddingCache
from searchkernel.indexing.semantic import embedding_identity
from searchkernel.ports import EmbeddingBatchProvider

from mcp_memory.config import EmbeddingsConfig
from mcp_memory.embedding_records import is_fallback_embedding_model

logger = logging.getLogger(__name__)

_MCP_MEMORY_TORCH_NUM_THREADS_ENV = "MCP_MEMORY_TORCH_NUM_THREADS"
_MCP_MEMORY_TORCH_INTEROP_THREADS_ENV = "MCP_MEMORY_TORCH_INTEROP_THREADS"
_DEFAULT_TORCH_NUM_THREADS = 4
_DEFAULT_TORCH_INTEROP_THREADS = 1
_TORCH_THREAD_CAP_INITIALIZED = False
_TORCH_THREAD_CAP_LOCK = threading.Lock()
_OLLAMA_REQUEST_SEMAPHORES: dict[tuple[str, str, int], threading.BoundedSemaphore] = {}
_OLLAMA_REQUEST_SEMAPHORES_LOCK = threading.Lock()


@dataclass(slots=True)
class EmbedderStatus:
    model_name: str
    backend: str
    model_cached: bool
    configured_model_name: str | None = None


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingsConfig) -> None:
        self._configured_model_name = config.model
        self._batch_size = config.batch_size
        self._model: Any | None = None
        self._use_fallback = False
        self._fallback = HashingEmbedder(model_name=f"hash:{config.model}")
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        if self._use_fallback:
            return self._fallback.model_name
        return self._configured_model_name

    @property
    def configured_model_name(self) -> str:
        return self._configured_model_name

    @property
    def encoder_namespace(self) -> str:
        """Return the stable namespace used by searchkernel caches."""
        provider_namespace = getattr(self._model, "encoder_namespace", None)
        if isinstance(provider_namespace, str) and provider_namespace:
            return provider_namespace
        return self.model_name

    @property
    def supports_persistent_embedding_cache(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._ensure_model_loaded(allow_download=False):
            return self._fallback.embed(texts)
        assert self._model is not None
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, vector)) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        if not self._ensure_model_loaded(allow_download=False):
            return self._fallback.embed([text])[0]
        assert self._model is not None
        query_embedder = getattr(self._model, "embed_query", None)
        if callable(query_embedder):
            return list(map(float, cast(Sequence[float], query_embedder(text))))
        query_encoder = getattr(self._model, "encode_query", None)
        if callable(query_encoder):
            vector = query_encoder(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return list(map(float, cast(Sequence[Sequence[float]], vector)[0]))
        vectors = self._model.encode(
            [text],
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return list(map(float, vectors[0]))

    def cache_model(self) -> bool:
        return self._ensure_model_loaded(allow_download=True)

    def status(self) -> EmbedderStatus:
        return EmbedderStatus(
            model_name=self.model_name,
            backend="fallback" if self._use_fallback else "sentence-transformer",
            model_cached=_is_model_cached_locally(self._configured_model_name),
            configured_model_name=self._configured_model_name,
        )

    def _ensure_model_loaded(self, *, allow_download: bool) -> bool:
        if self._model is not None:
            return True
        if self._use_fallback and not allow_download:
            return False

        with self._load_lock:
            if self._model is not None:
                return True
            if self._use_fallback and not allow_download:
                return False

            model = self._load_model(allow_download=allow_download)
            if model is None:
                if not allow_download:
                    self._use_fallback = True
                return False

            self._model = model
            self._use_fallback = False
            return True

    def _load_model(self, *, allow_download: bool) -> Any | None:
        cached_locally = _is_model_cached_locally(self._configured_model_name)
        if cached_locally:
            model = _load_sentence_transformer(self._configured_model_name, local_files_only=True)
            if model is not None:
                return model
        if not allow_download or os.environ.get("MCP_MEMORY_TEST_MODE") == "1":
            return None
        return _load_sentence_transformer(self._configured_model_name, local_files_only=False)


class OllamaEmbedder:
    def __init__(self, config: EmbeddingsConfig) -> None:
        from searchkernel.adapters.embedding import OllamaEmbeddingProvider

        self._configured_model_name = config.model
        semaphore_key = (
            config.ollama_base_url,
            config.model,
            config.ollama_max_concurrency,
        )
        with _OLLAMA_REQUEST_SEMAPHORES_LOCK:
            self._request_semaphore = _OLLAMA_REQUEST_SEMAPHORES.setdefault(
                semaphore_key,
                threading.BoundedSemaphore(config.ollama_max_concurrency),
            )
        self._provider = OllamaEmbeddingProvider(
            config.model, base_url=config.ollama_base_url
        )

    @property
    def model_name(self) -> str:
        return self._configured_model_name

    @property
    def dim(self) -> int:
        dimension = getattr(self._provider, "dim", None)
        if not isinstance(dimension, int) or dimension < 1:
            raise AttributeError("Ollama embedding dimension is unavailable")
        return dimension

    @property
    def configured_model_name(self) -> str:
        return self._configured_model_name

    @property
    def encoder_namespace(self) -> str:
        provider_namespace = getattr(self._provider, "encoder_namespace", None)
        if isinstance(provider_namespace, str) and provider_namespace:
            return provider_namespace
        return self.model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._request_semaphore:
            return self._provider.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        with self._request_semaphore:
            query_embedder = getattr(self._provider, "embed_query", None)
            if callable(query_embedder):
                return list(map(float, cast(Sequence[float], query_embedder(text))))
            vectors = self._provider.embed([text])
            if len(vectors) != 1:
                raise ValueError("Ollama embedder must return one query vector")
            return list(map(float, vectors[0]))

    def status(self) -> EmbedderStatus:
        return EmbedderStatus(
            model_name=self.model_name,
            backend="ollama",
            model_cached=True,
            configured_model_name=self._configured_model_name,
        )


class HashingEmbedder:
    def __init__(self, model_name: str = "hashing-local", dimensions: int = 64) -> None:
        self.model_name = model_name
        self._dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_text_to_unit_vector(text, self._dimensions) for text in texts]

    @property
    def encoder_namespace(self) -> str:
        return self.model_name

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def status(self) -> EmbedderStatus:
        return EmbedderStatus(
            model_name=self.model_name,
            backend="hashing",
            model_cached=True,
        )


class SQLiteCachedEmbeddingProvider:
    """Add best-effort content-hash reuse to a local embedding provider."""

    def __init__(self, provider: EmbeddingBatchProvider, cache_path: str | Path) -> None:
        self._provider = provider
        self._cache_path = Path(cache_path)
        self._cache: Any | None = None
        self._cache_namespace: str | None = None
        self._cache_disabled = False

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    @property
    def configured_model_name(self) -> str | None:
        configured_model_name = getattr(self._provider, "configured_model_name", None)
        return configured_model_name if isinstance(configured_model_name, str) else None

    @property
    def encoder_namespace(self) -> str:
        namespace = getattr(self._provider, "encoder_namespace", None)
        return namespace if isinstance(namespace, str) and namespace else self.model_name

    @property
    def dim(self) -> int:
        dimension = getattr(self._provider, "dim", None)
        if isinstance(dimension, int) and dimension > 0:
            return dimension
        dimensions = getattr(self._provider, "_dimensions", None)
        if isinstance(dimensions, int) and dimensions > 0:
            return dimensions
        raise AttributeError("embedding dimension is not available")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if is_fallback_embedding_model(self.model_name):
            return self._provider.embed(texts)
        cache = self._get_cache()
        if cache is None:
            return self._provider.embed(texts)

        namespace = cache.encoder_namespace
        content_hashes = [_embedding_content_hash(text, namespace) for text in texts]
        try:
            cached = cache.get_many(content_hashes)
        except Exception as exc:
            self._disable_cache(exc)
            return self._provider.embed(texts)

        vectors_by_hash = {content_hash: list(vector) for content_hash, vector in cached.items()}
        missing_texts: dict[str, str] = {
            content_hash: text
            for content_hash, text in zip(content_hashes, texts, strict=True)
            if content_hash not in vectors_by_hash
        }
        if missing_texts:
            computed = self._provider.embed(list(missing_texts.values()))
            if len(computed) != len(missing_texts):
                raise ValueError(
                    f"Embedding provider {self.model_name!r} returned {len(computed)} "
                    f"vectors for {len(missing_texts)} inputs"
                )
            computed_by_hash = dict(
                zip(missing_texts, computed, strict=True)
            )
            vectors_by_hash.update(
                {content_hash: list(vector) for content_hash, vector in computed_by_hash.items()}
            )
            self._put_computed_vectors(
                computed_by_hash,
                source_namespace=namespace,
                texts_by_hash=missing_texts,
            )

        return [vectors_by_hash[content_hash] for content_hash in content_hashes]

    def embed_query(self, text: str) -> list[float]:
        query_embedder = getattr(self._provider, "embed_query", None)
        if callable(query_embedder):
            return list(map(float, cast(Sequence[float], query_embedder(text))))
        vectors = self._provider.embed([text])
        if len(vectors) != 1:
            raise ValueError("embedding provider must return one query vector")
        return list(map(float, vectors[0]))

    def status(self) -> EmbedderStatus | Any:
        status = getattr(self._provider, "status", None)
        if callable(status):
            return status()
        return describe_embedder(self._provider)

    def _get_cache(self) -> Any | None:
        if self._cache_disabled:
            return None
        namespace = self.encoder_namespace
        if self._cache is not None and self._cache_namespace == namespace:
            return self._cache
        if self._cache is not None:
            close = getattr(self._cache, "close", None)
            if callable(close):
                close()
        try:
            self._cache = SQLiteEmbeddingCache(
                self._cache_path,
                namespace,
                dimension=0,
            )
        except Exception as exc:
            self._disable_cache(exc)
            return None
        self._cache_namespace = namespace
        return self._cache

    def _put_computed_vectors(
        self,
        vectors: dict[str, list[float]],
        *,
        source_namespace: str,
        texts_by_hash: dict[str, str],
    ) -> None:
        if is_fallback_embedding_model(self.model_name):
            return
        cache = self._get_cache()
        if cache is None:
            return
        vectors_to_store = vectors
        if cache.encoder_namespace != source_namespace:
            vectors_to_store = {
                _embedding_content_hash(texts_by_hash[content_hash], cache.encoder_namespace): vector
                for content_hash, vector in vectors.items()
            }
        try:
            cache.put_many(vectors_to_store)
        except Exception as exc:
            self._disable_cache(exc)

    def _disable_cache(self, exc: Exception) -> None:
        logger.warning("Embedding cache unavailable; continuing without reuse: %s", exc)
        self._cache_disabled = True
        self._cache = None
        self._cache_namespace = None


def with_local_embedding_cache(
    embedder: EmbeddingBatchProvider | None,
    cache_path: str | Path | None,
) -> EmbeddingBatchProvider | None:
    """Wrap only providers that explicitly opt into local content caching."""
    if embedder is None or cache_path is None:
        return embedder
    if not getattr(embedder, "supports_persistent_embedding_cache", False):
        return embedder
    return SQLiteCachedEmbeddingProvider(embedder, cache_path)


def _embedding_content_hash(text: str, encoder_namespace: str) -> str:
    return embedding_identity(text, encoder_namespace)


def build_embedder(config: EmbeddingsConfig) -> EmbeddingBatchProvider | None:
    if config.provider == "ollama":
        return OllamaEmbedder(config)
    return SentenceTransformerEmbedder(config)


def describe_embedder(embedder: Any) -> EmbedderStatus | None:
    if embedder is None:
        return None
    status = getattr(embedder, "status", None)
    if callable(status):
        result = status()
        if isinstance(result, EmbedderStatus):
            return result
    model_name = getattr(embedder, "model_name", None)
    if not isinstance(model_name, str) or not model_name.strip():
        return None
    return EmbedderStatus(
        model_name=model_name,
        backend=type(embedder).__name__,
        model_cached=False,
        configured_model_name=getattr(embedder, "configured_model_name", None),
    )


def _load_sentence_transformer(model_name: str, *, local_files_only: bool) -> Any | None:
    if local_files_only and not _is_model_cached_locally(model_name):
        return None
    _cap_torch_threads_before_sentence_transformer_load()
    try:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        model_path = snapshot_download(repo_id=model_name, local_files_only=local_files_only)
        return SentenceTransformer(model_path, local_files_only=True)
    except Exception as exc:
        mode = "cached" if local_files_only else "download"
        logger.warning("Failed to load %s embedding model %s: %s", mode, model_name, exc)
        return None


def _cap_torch_threads_before_sentence_transformer_load() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    global _TORCH_THREAD_CAP_INITIALIZED
    if _TORCH_THREAD_CAP_INITIALIZED:
        return

    with _TORCH_THREAD_CAP_LOCK:
        if _TORCH_THREAD_CAP_INITIALIZED:
            return
        _TORCH_THREAD_CAP_INITIALIZED = True

        try:
            import torch
        except ImportError:
            return

        _cap_torch_thread_count(
            current_threads=torch.get_num_threads(),
            desired_threads=_read_torch_thread_cap_from_env(
                _MCP_MEMORY_TORCH_NUM_THREADS_ENV,
                _DEFAULT_TORCH_NUM_THREADS,
            ),
            set_threads=torch.set_num_threads,
        )

        try:
            current_interop_threads = torch.get_num_interop_threads()
        except RuntimeError:
            return

        try:
            _cap_torch_thread_count(
                current_threads=current_interop_threads,
                desired_threads=_read_torch_thread_cap_from_env(
                    _MCP_MEMORY_TORCH_INTEROP_THREADS_ENV,
                    _DEFAULT_TORCH_INTEROP_THREADS,
                ),
                set_threads=torch.set_num_interop_threads,
            )
        except RuntimeError:
            return


def _cap_torch_thread_count(
    *,
    current_threads: int,
    desired_threads: int,
    set_threads: Callable[[int], None],
) -> None:
    if current_threads <= desired_threads:
        return
    set_threads(desired_threads)


def _read_torch_thread_cap_from_env(env_name: str, default: int) -> int:
    raw_value = os.getenv(env_name)
    if raw_value is None:
        return default
    try:
        parsed_value = int(raw_value)
    except ValueError:
        return default
    if parsed_value < 1:
        return default
    return parsed_value


def _is_model_cached_locally(model_name: str) -> bool:
    hub_cache = os.getenv("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        cache_root = Path(hub_cache)
    else:
        hf_home = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
        cache_root = hf_home / "hub"

    repo_dir = cache_root / f"models--{model_name.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    refs_dir = repo_dir / "refs"
    return (snapshots_dir.exists() and any(snapshots_dir.iterdir())) or refs_dir.exists()


def _hash_text_to_unit_vector(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    tokens = [token for token in text.lower().split() if token]
    if not tokens:
        return vector
    for token in tokens:
        digest = blake2b(token.encode("utf-8"), digest_size=16).digest()
        slot = int.from_bytes(digest[:2], "big") % dimensions
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[slot] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
