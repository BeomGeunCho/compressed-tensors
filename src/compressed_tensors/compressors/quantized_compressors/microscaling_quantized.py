# Copyright (c) 2021 - present / Neuralmagic, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Dict, Optional, Tuple

import torch
from compressed_tensors.compressors.base import BaseCompressor
from compressed_tensors.compressors.quantized_compressors.base import (
    BaseQuantizationCompressor,
)
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import QuantizationArgs
from compressed_tensors.quantization.lifecycle.forward import dequantize, quantize
from compressed_tensors.quantization.quant_args import (
    MXFP8_E4M3_DATA,
)
from torch import Tensor


__all__ = ["MicroscalingQuantizedCompressor"]


@BaseCompressor.register(name=CompressionFormat.microscaling.value)
class MicroscalingQuantizedCompressor(BaseQuantizationCompressor):
    """
    Implements compression for microscaling quantization (Mixed Precision Float formats).
    Supports E4M3 format for weights and E5M2 format for activations.
    Stores scale values as 2^n format with uint8 exponents for memory efficiency.
    """

    @property
    def compression_param_names(self) -> Tuple[str]:
        """
        Returns a tuple of compression parameter names introduced by
        the compressor during compression
        """
        return (
            "weight",
            "weight_scale_exponent",  # Store as uint8 exponents instead of full scale values
            "weight_zero_point",
            "weight_g_idx",
            "weight_global_scale",
        )

    def compression_param_info(
        self,
        weight_shape: torch.Size,
        quantization_args: Optional[QuantizationArgs] = None,
    ) -> Dict[str, Tuple[torch.Size, torch.dtype]]:
        """
        Creates a dictionary of expected shapes and dtypes for each compression
            parameter used by the compressor

        :param weight_shape: uncompressed weight shape
        :param quantization_args: quantization parameters for the weight
        :return: dictionary mapping compressed parameter names to shape and dtype
        """
        if quantization_args is None:
            # Default to E4M3 for weights
            dtype = MXFP8_E4M3_DATA.dtype
        else:
            dtype = quantization_args.pytorch_dtype()
        
        # Calculate scale exponent shape (same as original scale shape)
        if quantization_args and quantization_args.strategy == "tensor_group":
            num_groups = (weight_shape[1] + quantization_args.group_size - 1) // quantization_args.group_size
            scale_shape = (weight_shape[0], num_groups)
        else:
            scale_shape = weight_shape
        
        return {
            "weight": (weight_shape, dtype),
            "weight_scale_exponent": (scale_shape, torch.uint8),  # Store exponents as uint8
        }

    def _scale_to_exponent(self, scale: Tensor) -> Tensor:
        """
        Convert scale values to uint8 exponents (2^n format)
        
        :param scale: scale tensor with values that are powers of 2
        :return: uint8 tensor with exponents
        """
        # Calculate log2 of scale values
        # Add small epsilon to avoid log(0)
        epsilon = 1e-8
        scale_safe = torch.clamp(scale, min=epsilon)
        exponents = torch.log2(scale_safe)
        
        # Convert to uint8 (assuming exponents are in reasonable range)
        # For microscaling, exponents are typically negative (e.g., -14 to -9)
        # We need to offset them to fit in uint8 range (0-255)
        # Add 128 to shift range from [-128, 127] to [0, 255]
        exponents_offset = exponents + 128
        
        # Clamp to uint8 range (0-255)
        exponents_clamped = torch.clamp(exponents_offset, min=0, max=255)
        exponents_uint8 = exponents_clamped.to(torch.uint8)
        
        return exponents_uint8

    def _exponent_to_scale(self, exponents: Tensor) -> Tensor:
        """
        Convert uint8 exponents back to scale values
        
        :param exponents: uint8 tensor with exponents
        :return: scale tensor
        """
        # Convert back to float and remove offset
        # Subtract 128 to shift range back from [0, 255] to [-128, 127]
        exponents_float = exponents.to(torch.float32) - 128
        scale = torch.pow(2.0, exponents_float)
        return scale

    def compress_weight(
        self,
        weight: Tensor,
        scale: Tensor,
        global_scale: Tensor,
        quantization_args: QuantizationArgs,
        zero_point: Optional[Tensor] = None,
        g_idx: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compresses a single uncompressed weight using MXFP8 quantization

        :param weight: uncompressed weight tensor
        :param scale: quantization scale for weight
        :param global_scale: global scale for TENSOR_GROUP strategy
        :param quantization_args: quantization parameters for weight
        :param zero_point: quantization zero point for weight
        :param g_idx: optional mapping from column index to group index
        :param device: optional device to move compressed output to
        :return: dictionary of compressed weight data
        """
        # Quantize the weight using the specified microscaling format
        quantized_weight = quantize(
            x=weight,
            scale=scale,
            global_scale=global_scale,
            zero_point=zero_point,
            args=quantization_args,
            g_idx=g_idx,
        )

        compressed_dict = {}
        if device is not None:
            quantized_weight = quantized_weight.to(device)
        
        # Store all necessary parameters for decompression
        compressed_dict["weight"] = quantized_weight
        
        # Convert scale to uint8 exponents for memory efficiency
        scale_exponents = self._scale_to_exponent(scale)
        compressed_dict["weight_scale_exponent"] = scale_exponents
        
        if zero_point is not None:
            compressed_dict["weight_zero_point"] = zero_point
        if g_idx is not None:
            compressed_dict["weight_g_idx"] = g_idx
        compressed_dict["weight_global_scale"] = global_scale

        return compressed_dict

    def decompress_weight(
        self,
        compressed_data: Dict[str, Tensor],
        quantization_args: Optional[QuantizationArgs] = None,
    ) -> torch.Tensor:
        """
        Decompresses a single compressed weight using microscaling quantization

        :param compressed_data: dictionary containing compressed weight data
        :param quantization_args: quantization parameters for the weight
        :return: decompressed weight tensor
        """
        weight = compressed_data["weight"]
        scale_exponents = compressed_data["weight_scale_exponent"]
        zero_point = compressed_data.get("weight_zero_point", None)
        global_scale = compressed_data.get("weight_global_scale", None)

        # Convert exponents back to scale values
        scale = self._exponent_to_scale(scale_exponents)

        # Dequantize the weight
        decompressed_weight = dequantize(
            x_q=weight,
            scale=scale,
            zero_point=zero_point,
            global_scale=global_scale,
        )

        return decompressed_weight
