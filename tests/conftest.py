"""Shared pytest fixtures for CrossNet testing."""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any
import pytest
import numpy as np
import torch
import h5py


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    try:
        yield Path(temp_dir)
    finally:
        shutil.rmtree(temp_dir)


@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """Create a sample tensor for testing."""
    return torch.randn(1, 3, 64, 64)


@pytest.fixture
def sample_flow() -> torch.Tensor:
    """Create a sample optical flow tensor."""
    return torch.randn(1, 2, 64, 64)


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Create mock configuration for testing."""
    return {
        'batch_size': 2,
        'learning_rate': 0.0001,
        'num_epochs': 10,
        'checkpoint_dir': './test_checkpoints/',
        'dataset': 'test',
        'loss_function': 'CharbonnierLoss'
    }


@pytest.fixture
def sample_hdf5_file(temp_dir: Path) -> Path:
    """Create a sample HDF5 file for testing dataset loading."""
    hdf5_file = temp_dir / "test_data.h5"
    
    with h5py.File(hdf5_file, 'w') as f:
        # Create sample data matching the expected format
        img_hr = np.random.randint(0, 255, (10, 256, 256, 3), dtype=np.uint8)
        img_lr = np.random.randint(0, 255, (10, 64, 64, 3), dtype=np.uint8)
        img_mdsr = np.random.randint(0, 255, (10, 256, 256, 3), dtype=np.uint8)
        img_lr_upsample = np.random.randint(0, 255, (10, 256, 256, 3), dtype=np.uint8)
        
        f.create_dataset('img_HR', data=img_hr)
        f.create_dataset('img_LR', data=img_lr)
        f.create_dataset('img_MDSR', data=img_mdsr)
        f.create_dataset('img_LR_upsample', data=img_lr_upsample)
    
    return hdf5_file


@pytest.fixture
def mock_cuda_device():
    """Mock CUDA device for testing without GPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


@pytest.fixture
def sample_checkpoint_data() -> Dict[str, Any]:
    """Create sample checkpoint data for testing."""
    return {
        'epoch': 5,
        'model_state_dict': {},
        'optimizer_state_dict': {},
        'loss': 0.5,
        'best_psnr': 28.5
    }


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Set up test environment before each test."""
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Ensure consistent behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@pytest.fixture
def mock_model_weights(temp_dir: Path) -> Path:
    """Create mock model weights file for testing."""
    weights_file = temp_dir / "test_weights.pth"
    
    # Create dummy state dict
    state_dict = {
        'conv1.weight': torch.randn(64, 3, 3, 3),
        'conv1.bias': torch.randn(64),
        'conv2.weight': torch.randn(128, 64, 3, 3),
        'conv2.bias': torch.randn(128)
    }
    
    torch.save(state_dict, weights_file)
    return weights_file


@pytest.fixture
def sample_image_data() -> np.ndarray:
    """Create sample image data for testing."""
    # Create a simple test image (RGB)
    return np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)


@pytest.fixture
def mock_dataset_config() -> Dict[str, str]:
    """Create mock dataset configuration."""
    return {
        'train_data_path': '/path/to/train.h5',
        'val_data_path': '/path/to/val.h5',
        'test_data_path': '/path/to/test.h5'
    }