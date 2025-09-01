"""Validation tests to ensure testing infrastructure is working correctly."""

import pytest
import torch
import numpy as np
import h5py
from pathlib import Path


class TestSetupValidation:
    """Test class to validate testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_imports(self):
        """Test that all required dependencies can be imported."""
        import torch
        import numpy as np
        import h5py
        
        assert torch.__version__ is not None
        assert np.__version__ is not None
        assert h5py.__version__ is not None
        
        # Test cv2 import separately since it may fail in some environments
        try:
            import cv2
            assert cv2.__version__ is not None
        except ImportError:
            pytest.skip("OpenCV not available in this environment")
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, sample_tensor, mock_config):
        """Test that pytest fixtures are working correctly."""
        assert temp_dir.exists()
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (1, 3, 64, 64)
        assert isinstance(mock_config, dict)
        assert 'batch_size' in mock_config
    
    @pytest.mark.unit
    def test_torch_operations(self, sample_tensor):
        """Test basic PyTorch operations."""
        # Test tensor operations
        result = sample_tensor * 2
        assert result.shape == sample_tensor.shape
        
        # Test device handling
        if torch.cuda.is_available():
            cuda_tensor = sample_tensor.cuda()
            assert cuda_tensor.device.type == 'cuda'
    
    @pytest.mark.unit
    def test_numpy_operations(self, sample_image_data):
        """Test NumPy operations."""
        assert sample_image_data.shape == (256, 256, 3)
        assert sample_image_data.dtype == np.uint8
        
        # Test basic operations
        mean_val = np.mean(sample_image_data)
        assert 0 <= mean_val <= 255
    
    @pytest.mark.integration
    def test_hdf5_file_creation(self, sample_hdf5_file):
        """Test HDF5 file creation and reading."""
        assert sample_hdf5_file.exists()
        
        with h5py.File(sample_hdf5_file, 'r') as f:
            assert 'img_HR' in f
            assert 'img_LR' in f
            assert 'img_MDSR' in f
            assert 'img_LR_upsample' in f
            
            # Test data shapes
            assert f['img_HR'].shape == (10, 256, 256, 3)
            assert f['img_LR'].shape == (10, 64, 64, 3)
    
    @pytest.mark.unit
    def test_temp_directory_cleanup(self, temp_dir):
        """Test that temporary directory is properly created."""
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        
        assert test_file.exists()
        assert test_file.read_text() == "test content"
    
    @pytest.mark.slow
    def test_torch_model_creation(self):
        """Test creation of a simple PyTorch model."""
        import torch.nn as nn
        
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1)
        )
        
        # Test forward pass
        input_tensor = torch.randn(1, 3, 64, 64)
        output = model(input_tensor)
        
        assert output.shape == (1, 3, 64, 64)
        assert not torch.isnan(output).any()
    
    def test_project_structure(self):
        """Test that project structure is as expected."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories
        assert (project_root / "Model").exists()
        assert (project_root / "ref_utils").exists()
        assert (project_root / "tests").exists()
        
        # Check configuration files
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / ".gitignore").exists()
        
        # Check test structure
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        assert (project_root / "tests" / "conftest.py").exists()


def test_standalone_function():
    """Test that standalone test functions work."""
    assert 2 + 2 == 4