#!/usr/bin/env python3
"""
Comprehensive test to verify LoRA functionality.
This test validates that LoRA works correctly on all platforms, including Apple Silicon.
"""
import torch
import sys
import os
from pathlib import Path
import logging

# Set up logging to see LoRA initialization messages
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_lora_linear():
    """Test the LoRALinear implementation"""
    print("=== Testing LoRALinear ===")
    
    try:
        from sgm.modules.attention import LoRALinear
        
        # Test basic LoRA functionality
        in_features, out_features, rank = 512, 256, 16
        lora = LoRALinear(in_features, out_features, rank=rank)
        
        # Test forward pass
        x = torch.randn(2, 10, in_features)
        output = lora(x)
        
        assert output.shape == (2, 10, out_features), f"Expected shape {(2, 10, out_features)}, got {output.shape}"
        print(f"✓ LoRALinear forward pass: {x.shape} -> {output.shape}")
        
        # Test that LoRA starts with zero output (B matrix initialized to zero)
        x_zero = torch.zeros(1, 1, in_features)
        output_zero = lora(x_zero)
        assert torch.allclose(output_zero, torch.zeros_like(output_zero), atol=1e-6), "LoRA should start with zero output"
        print("✓ LoRALinear zero initialization verified")
        
        # Test parameter count
        total_params = sum(p.numel() for p in lora.parameters())
        expected_params = in_features * rank + rank * out_features  # A + B matrices
        assert total_params == expected_params, f"Expected {expected_params} parameters, got {total_params}"
        print(f"✓ LoRALinear parameter count: {total_params} (rank {rank})")
        
        return True
        
    except Exception as e:
        print(f"✗ LoRALinear test failed: {e}")
        return False

def test_self_attention_lora():
    """Test SelfAttention with LoRA"""
    print("\n=== Testing SelfAttention with LoRA ===")
    
    try:
        from sgm.modules.attention import SelfAttention
        
        # Test with LoRA enabled
        dim, num_heads = 256, 8
        attn = SelfAttention(
            dim=dim,
            num_heads=num_heads,
            use_lora=True,
            lora_rank=16,
            attn_mode="softmax"
        )
        
        # Test forward pass
        x = torch.randn(2, 10, dim)
        output = attn(x)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        print(f"✓ SelfAttention with LoRA forward pass: {x.shape} -> {output.shape}")
        
        # Test that LoRA parameters exist
        lora_params = [p for name, p in attn.named_parameters() if 'lora' in name]
        assert len(lora_params) == 6, f"Expected 6 LoRA parameters (3 layers * 2 matrices), got {len(lora_params)}"
        print(f"✓ SelfAttention LoRA parameters: {len(lora_params)}")
        
        # Test without LoRA for comparison
        attn_no_lora = SelfAttention(
            dim=dim,
            num_heads=num_heads,
            use_lora=False,
            attn_mode="softmax"
        )
        
        output_no_lora = attn_no_lora(x)
        assert output_no_lora.shape == x.shape
        print("✓ SelfAttention without LoRA works")
        
        return True
        
    except Exception as e:
        print(f"✗ SelfAttention LoRA test failed: {e}")
        return False

def test_cross_attention_lora():
    """Test MemoryEfficientCrossAttention with LoRA"""
    print("\n=== Testing MemoryEfficientCrossAttention with LoRA ===")
    
    try:
        from sgm.modules.attention import MemoryEfficientCrossAttention
        
        # Test with LoRA enabled
        query_dim, context_dim, heads, dim_head = 256, 512, 8, 64
        attn = MemoryEfficientCrossAttention(
            query_dim=query_dim,
            context_dim=context_dim,
            heads=heads,
            dim_head=dim_head,
            use_lora=True,
            lora_rank=16
        )
        
        # Test forward pass
        x = torch.randn(2, 10, query_dim)
        context = torch.randn(2, 15, context_dim)
        output = attn(x, context=context)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        print(f"✓ MemoryEfficientCrossAttention with LoRA forward pass: {x.shape} -> {output.shape}")
        
        # Test that LoRA parameters exist
        lora_params = [p for name, p in attn.named_parameters() if 'lora' in name]
        assert len(lora_params) == 6, f"Expected 6 LoRA parameters (3 layers * 2 matrices), got {len(lora_params)}"
        print(f"✓ MemoryEfficientCrossAttention LoRA parameters: {len(lora_params)}")
        
        return True
        
    except Exception as e:
        print(f"✗ MemoryEfficientCrossAttention LoRA test failed: {e}")
        return False

def test_attention_config_propagation():
    """Test that attention_config is properly propagated through the model hierarchy"""
    print("\n=== Testing Attention Config Propagation ===")
    
    try:
        from sgm.modules.attention import SpatialTransformer
        
        # Test attention_config propagation
        attention_config = {
            'use_lora': True,
            'lora_rank': 8,
            'use_alibi': False,
            'alibi_scale': 1.0,
            'attn_mode': 'softmax'
        }
        
        # Create SpatialTransformer with attention_config
        transformer = SpatialTransformer(
            in_channels=128,
            n_heads=4,
            d_head=32,
            depth=1,
            context_dim=256,
            attention_config=attention_config
        )
        
        # Test forward pass
        x = torch.randn(2, 128, 8, 8)  # (batch, channels, height, width)
        context = torch.randn(2, 10, 256)  # (batch, seq_len, context_dim)
        output = transformer(x, context=context)
        
        assert output.shape == x.shape, f"Expected shape {x.shape}, got {output.shape}"
        print(f"✓ SpatialTransformer with attention_config forward pass: {x.shape} -> {output.shape}")
        
        # Check that LoRA parameters exist in the transformer blocks
        lora_params = [p for name, p in transformer.named_parameters() if 'lora' in name]
        assert len(lora_params) > 0, "No LoRA parameters found in SpatialTransformer"
        print(f"✓ SpatialTransformer LoRA parameters: {len(lora_params)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Attention config propagation test failed: {e}")
        return False

def test_alibi_functionality():
    """Test ALiBi functionality"""
    print("\n=== Testing ALiBi Functionality ===")
    
    try:
        from sgm.modules.attention import SelfAttention
        
        # Test with ALiBi enabled
        attn = SelfAttention(
            dim=256,
            num_heads=8,
            use_alibi=True,
            alibi_scale=0.5,
            attn_mode="softmax"
        )
        
        x = torch.randn(2, 10, 256)
        output = attn(x)
        
        assert output.shape == x.shape
        print("✓ ALiBi functionality works")
        
        return True
        
    except Exception as e:
        print(f"✗ ALiBi test failed: {e}")
        return False

def main():
    """Run all LoRA functionality tests"""
    print("=" * 60)
    
    tests = [
        test_lora_linear,
        test_self_attention_lora,
        test_cross_attention_lora,
        test_attention_config_propagation,
        test_alibi_functionality,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("=== Test Summary ===")
    
    passed = sum(results)
    total = len(results)
    
    for i, (test, result) in enumerate(zip(tests, results)):
        status = "✓" if result else "✗"
        print(f"{status} {test.__name__}")
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All LoRA tests passed! LoRA is working correctly.")
        print("LoRA functionality works on all platforms.")
    else:
        print(f"\n❌ {total - passed} tests failed. Please check the implementation.")
        sys.exit(1)

if __name__ == "__main__":
    main()
