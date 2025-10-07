#!/usr/bin/env python3
"""
Data Download Script for Neuromorphic Vision-to-Control Pipeline

This script downloads the required dataset from Dataverse for the fully neuromorphic
vision and control for autonomous drone flight project.

Dataset: https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/QTFHQX
"""

import os
import sys
import requests
import hashlib
import zipfile
from pathlib import Path
from tqdm import tqdm
import argparse


class DatasetDownloader:
    """Handles downloading and validation of the neuromorphic drone dataset."""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Dataset file information from Dataverse
        self.files = {
            "sr_dataset_gt.zip": {
                "file_id": "424295",
                "size": "5.1 GB",
                "description": "Ground truth dataset with event data and labels"
            },
            "vision_final.zip": {
                "file_id": "424296", 
                "size": "908.0 KB",
                "description": "Vision model weights and configurations"
            }
        }
        
        self.base_url = "https://dataverse.nl/api/access/datafile/"
        
    def download_file(self, file_name, file_info, verify=True):
        """
        Download a single file with progress tracking and optional verification.
        
        Args:
            file_name (str): Name of the file to download
            file_info (dict): File information including ID and size
            verify (bool): Whether to verify the download
        """
        file_path = self.data_dir / file_name
        url = f"{self.base_url}{file_info['file_id']}"
        
        print(f"\nDownloading {file_name} ({file_info['size']})...")
        print(f"Description: {file_info['description']}")
        print(f"URL: {url}")
        
        try:
            response = requests.get(url, stream=True, allow_redirects=True)
            response.raise_for_status()
            
            # Get file size for progress bar
            total_size = int(response.headers.get('content-length', 0))
            
            with open(file_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=file_name) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            print(f"✓ Successfully downloaded {file_name}")
            
            if verify:
                self.verify_download(file_path, file_name)
                
        except requests.exceptions.RequestException as e:
            print(f"✗ Failed to download {file_name}: {e}")
            return False
        except Exception as e:
            print(f"✗ Error downloading {file_name}: {e}")
            return False
            
        return True
    
    def verify_download(self, file_path, file_name):
        """Verify that the downloaded file is not corrupted."""
        if not file_path.exists():
            print(f"✗ File {file_name} not found after download")
            return False
            
        file_size = file_path.stat().st_size
        if file_size == 0:
            print(f"✗ File {file_name} is empty")
            return False
            
        print(f"✓ File {file_name} verified ({file_size:,} bytes)")
        return True
    
    def extract_zip(self, file_name):
        """Extract a zip file to the data directory."""
        file_path = self.data_dir / file_name
        extract_dir = self.data_dir / file_name.replace('.zip', '')
        
        if not file_path.exists():
            print(f"✗ Cannot extract {file_name}: file not found")
            return False
            
        print(f"Extracting {file_name}...")
        try:
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            print(f"✓ Successfully extracted {file_name}")
            return True
        except zipfile.BadZipFile:
            print(f"✗ {file_name} is not a valid zip file")
            return False
        except Exception as e:
            print(f"✗ Error extracting {file_name}: {e}")
            return False
    
    def download_all(self, extract=True, verify=True):
        """
        Download all dataset files.
        
        Args:
            extract (bool): Whether to extract zip files after downloading
            verify (bool): Whether to verify downloads
        """
        print("=" * 60)
        print("Neuromorphic Vision-to-Control Dataset Downloader")
        print("=" * 60)
        print(f"Data directory: {self.data_dir.absolute()}")
        print(f"Total files: {len(self.files)}")
        print()
        
        success_count = 0
        total_files = len(self.files)
        
        for file_name, file_info in self.files.items():
            print(f"[{success_count + 1}/{total_files}] Processing {file_name}")
            
            # Check if file already exists
            file_path = self.data_dir / file_name
            if file_path.exists():
                print(f"✓ {file_name} already exists, skipping download")
                if verify:
                    if self.verify_download(file_path, file_name):
                        success_count += 1
                else:
                    success_count += 1
            else:
                if self.download_file(file_name, file_info, verify):
                    success_count += 1
            
            # Extract if requested
            if extract and file_name.endswith('.zip'):
                extract_dir = self.data_dir / file_name.replace('.zip', '')
                if not extract_dir.exists():
                    if not self.extract_zip(file_name):
                        print(f"✗ Failed to extract {file_name}")
                else:
                    print(f"✓ {file_name} already extracted")
        
        print("\n" + "=" * 60)
        print(f"Download Summary: {success_count}/{total_files} files processed successfully")
        
        if success_count == total_files:
            print("✓ All files downloaded successfully!")
            self.print_dataset_structure()
        else:
            print("✗ Some files failed to download. Please check the errors above.")
            
        return success_count == total_files
    
    def print_dataset_structure(self):
        """Print the structure of the downloaded dataset."""
        print("\nDataset Structure:")
        print("-" * 40)
        
        for item in sorted(self.data_dir.rglob('*')):
            if item.is_file():
                rel_path = item.relative_to(self.data_dir)
                size = item.stat().st_size
                size_str = self.format_size(size)
                print(f"  {rel_path} ({size_str})")
            elif item.is_dir() and item != self.data_dir:
                rel_path = item.relative_to(self.data_dir)
                print(f"  {rel_path}/")
    
    @staticmethod
    def format_size(size_bytes):
        """Format file size in human readable format."""
        if size_bytes == 0:
            return "0B"
        size_names = ["B", "KB", "MB", "GB", "TB"]
        i = 0
        while size_bytes >= 1024 and i < len(size_names) - 1:
            size_bytes /= 1024.0
            i += 1
        return f"{size_bytes:.1f}{size_names[i]}"


def main():
    """Main function to handle command line arguments and run the downloader."""
    parser = argparse.ArgumentParser(
        description="Download the neuromorphic vision-to-control dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_data.py                    # Download all files
  python download_data.py --no-extract      # Download without extracting
  python download_data.py --data-dir ./my_data  # Custom data directory
        """
    )
    
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory to store downloaded data (default: data)"
    )
    
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download files without extracting zip archives"
    )
    
    parser.add_argument(
        "--no-verify",
        action="store_true", 
        help="Skip verification of downloaded files"
    )
    
    parser.add_argument(
        "--list-files",
        action="store_true",
        help="List available files and exit"
    )
    
    args = parser.parse_args()
    
    # Create downloader instance
    downloader = DatasetDownloader(args.data_dir)
    
    if args.list_files:
        print("Available files:")
        for file_name, file_info in downloader.files.items():
            print(f"  {file_name} ({file_info['size']}) - {file_info['description']}")
        return
    
    # Download all files
    success = downloader.download_all(
        extract=not args.no_extract,
        verify=not args.no_verify
    )
    
    if success:
        print("\n🎉 Dataset download completed successfully!")
        print(f"Data is available in: {downloader.data_dir.absolute()}")
    else:
        print("\n❌ Dataset download failed. Please check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
