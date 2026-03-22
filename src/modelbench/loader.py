"""
Unified model loader for ModelBench.
Supports HuggingFace Transformers, GGUF (llama-cpp-python), and GPTQ models.

Author: Jayant Sharma
"""

from __future__ import annotations

import gc
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from modelbench.models import ModelFormat, ModelInfo

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Raised when a model cannot be loaded."""
    pass


class ModelLoader:
    """
    Unified model loader supporting multiple formats.
    
    Automatically detects model format from the path/name and loads
    with optimal settings for the available GPU.
    
    Supported formats:
        - HuggingFace Transformers (safetensors, pytorch, bfloat16/float16)
        - GGUF via llama-cpp-python
        - GPTQ via auto-gptq
    """

    GGUF_EXTENSIONS = {".gguf", ".ggml"}
    GPTQ_INDICATORS = {"gptq", "4bit", "8bit", "quantized"}
    AWQ_INDICATORS = {"awq"}

    DEFAULT_PROMPTS = {
        "short": "Hello, how are you today?",
        "medium": (
            "Explain the concept of transformer architecture in deep learning, "
            "including the attention mechanism, positional encoding, and how "
            "it differs from recurrent neural networks."
        ),
        "long": (
            "Write a comprehensive analysis of the impact of large language models "
            "on modern software development practices. Cover the following aspects: "
            "1) Code generation and its accuracy, 2) Documentation automation, "
            "3) Testing and debugging assistance, 4) Security implications of "
            "AI-generated code, 5) The changing role of software engineers, "
            "6) Ethical considerations around AI-assisted development, "
            "7) Future predictions for the next 5 years. Provide specific examples "
            "and data points where possible, and discuss both the benefits and "
            "potential risks associated with each aspect. Consider different "
            "programming paradigms and how LLMs handle them differently."
        ),
    }

    def __init__(
        self,
        model_path: str,
        model_format: Optional[ModelFormat] = None,
        dtype: str = "auto",
        gpu_device: int = 0,
        context_length: int = 2048,
        gpu_layers: int = -1,
    ):
        self.model_path = model_path
        self.model_format = model_format or self._detect_format(model_path)
        self.dtype = dtype
        self.gpu_device = gpu_device
        self.context_length = context_length
        self.gpu_layers = gpu_layers
        self._model = None
        self._tokenizer = None
        self._llama_model = None

    @classmethod
    def _detect_format(cls, model_path: str) -> ModelFormat:
        """Auto-detect model format from path or name."""
        path = Path(model_path)
        lower_name = model_path.lower()

        if path.suffix in cls.GGUF_EXTENSIONS:
            return ModelFormat.GGUF
        if path.is_file() and path.suffix in cls.GGUF_EXTENSIONS:
            return ModelFormat.GGUF
        if path.is_dir():
            gguf_files = list(path.glob("*.gguf"))
            if gguf_files:
                return ModelFormat.GGUF
        if any(ind in lower_name for ind in cls.GPTQ_INDICATORS):
            return ModelFormat.GPTQ
        if any(ind in lower_name for ind in cls.AWQ_INDICATORS):
            return ModelFormat.AWQ
        return ModelFormat.HUGGINGFACE

    def _resolve_dtype(self) -> "torch.dtype":
        """Resolve the dtype string to a torch dtype."""
        import torch
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if self.dtype == "auto":
            if torch.cuda.is_available():
                capability = torch.cuda.get_device_capability(self.gpu_device)
                if capability[0] >= 8:
                    return torch.bfloat16
            return torch.float16
        return dtype_map.get(self.dtype, torch.float16)

    def _get_gpu_memory_gb(self) -> float:
        """Get available GPU memory in GB."""
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(self.gpu_device)
                total_mem = getattr(props, "total_memory", getattr(props, "total_mem", 0))
                return total_mem / (1024 ** 3)
        except Exception:
            pass
        return 0.0

    def load(self) -> Tuple[Any, Any, ModelInfo]:
        """
        Load model and tokenizer, return (model, tokenizer, model_info).
        
        For GGUF models, model is the Llama object and tokenizer is None.
        """
        logger.info(f"Loading model: {self.model_path} (format: {self.model_format})")

        if self.model_format == ModelFormat.GGUF:
            return self._load_gguf()
        elif self.model_format == ModelFormat.GPTQ:
            return self._load_gptq()
        elif self.model_format == ModelFormat.AWQ:
            return self._load_awq()
        else:
            return self._load_huggingface()

    def _load_huggingface(self) -> Tuple[Any, Any, ModelInfo]:
        """Load a HuggingFace Transformers model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

        resolved_dtype = self._resolve_dtype()
        logger.info(f"Loading HuggingFace model with dtype={resolved_dtype}")

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        gpu_mem = self._get_gpu_memory_gb()
        load_kwargs = {
            "torch_dtype": resolved_dtype,
            "trust_remote_code": True,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }
        if gpu_mem > 0 and gpu_mem < 12:
            load_kwargs["load_in_8bit"] = True
            logger.info("GPU memory < 12GB, enabling 8-bit quantization")

        model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        param_billion = param_count / 1e9

        model_info = ModelInfo(
            name=self.model_path,
            format=ModelFormat.HUGGINGFACE,
            parameters_billion=round(param_billion, 2),
            dtype=str(resolved_dtype).replace("torch.", ""),
            context_length=getattr(config, "max_position_embeddings", self.context_length),
            vocab_size=getattr(config, "vocab_size", None),
            architecture=config.architectures[0] if hasattr(config, "architectures") and config.architectures else None,
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer, model_info

    def _load_gguf(self) -> Tuple[Any, None, ModelInfo]:
        """Load a GGUF model via llama-cpp-python."""
        from llama_cpp import Llama

        model_path = self.model_path
        path = Path(model_path)
        if path.is_dir():
            gguf_files = sorted(path.glob("*.gguf"))
            if not gguf_files:
                raise ModelLoadError(f"No .gguf files found in {model_path}")
            model_path = str(gguf_files[0])
            logger.info(f"Found GGUF file: {model_path}")

        n_gpu_layers = self.gpu_layers if self.gpu_layers >= 0 else 999

        llm = Llama(
            model_path=model_path,
            n_ctx=self.context_length,
            n_gpu_layers=n_gpu_layers,
            n_batch=512,
            verbose=False,
        )
        self._llama_model = llm

        file_size_gb = os.path.getsize(model_path) / (1024 ** 3)
        quant_match = re.search(r"[Qq](\d+)_([A-Za-z0-9_]+)", Path(model_path).stem)
        quantization = quant_match.group(0) if quant_match else None

        model_info = ModelInfo(
            name=Path(model_path).stem,
            format=ModelFormat.GGUF,
            quantization=quantization,
            dtype="gguf-quantized",
            context_length=self.context_length,
            file_size_gb=round(file_size_gb, 2),
        )

        return llm, None, model_info

    def _load_gptq(self) -> Tuple[Any, Any, ModelInfo]:
        """Load a GPTQ model via auto-gptq."""
        import torch
        from transformers import AutoTokenizer, AutoConfig

        tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)

        try:
            from auto_gptq import AutoGPTQForCausalLM
            model = AutoGPTQForCausalLM.from_quantized(
                self.model_path,
                device=f"cuda:{self.gpu_device}",
                trust_remote_code=True,
                use_safetensors=True,
            )
        except ImportError:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map="auto",
                trust_remote_code=True,
            )
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        model_info = ModelInfo(
            name=self.model_path,
            format=ModelFormat.GPTQ,
            parameters_billion=round(param_count / 1e9, 2),
            quantization="GPTQ",
            dtype="int4-gptq",
            context_length=getattr(config, "max_position_embeddings", self.context_length),
            vocab_size=getattr(config, "vocab_size", None),
            architecture=config.architectures[0] if hasattr(config, "architectures") and config.architectures else None,
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer, model_info

    def _load_awq(self) -> Tuple[Any, Any, ModelInfo]:
        """Load an AWQ model."""
        import torch
        from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        model_info = ModelInfo(
            name=self.model_path,
            format=ModelFormat.AWQ,
            parameters_billion=round(param_count / 1e9, 2),
            quantization="AWQ",
            dtype="int4-awq",
            context_length=getattr(config, "max_position_embeddings", self.context_length),
            vocab_size=getattr(config, "vocab_size", None),
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer, model_info

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        logger.info("Unloading model and freeing GPU memory...")
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if self._llama_model is not None:
            del self._llama_model
            self._llama_model = None

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    @classmethod
    def get_default_prompts(cls, category: str) -> str:
        """Get default benchmark prompt for a category."""
        return cls.DEFAULT_PROMPTS.get(category, cls.DEFAULT_PROMPTS["short"])
