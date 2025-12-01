# --- 1. Download Julia tarball (version 1.10 LTS) ---
wget https://julialang-s3.julialang.org/bin/linux/x64/1.10.10/julia-1.10.10-linux-x86_64.tar.gz  # LTS version

# Extract the tarball
tar -xvzf julia-1.10.10-linux-x86_64.tar.gz

# Move Julia to /opt for system-wide access
sudo mv julia-1.10.10 /opt/

# Create a symbolic link to make Julia accessible globally
sudo ln -s /opt/julia-1.10.10/bin/julia /usr/local/bin/julia

# Verify Julia installation
julia --version

# --- 2. Install NVIDIA Driver and CUDA Toolkit ---
# Update system packages
sudo apt update
sudo apt upgrade -y

# Install the NVIDIA driver (ensure this is the correct version for your GPU, e.g., RTX 5060)
sudo apt install nvidia-driver-525  # Replace with the correct driver version for RTX 5060

# Install the CUDA toolkit (adjust version if necessary)
sudo apt install nvidia-cuda-toolkit

# After installing CUDA and the driver, reboot the system to apply changes
sudo reboot

# Verify CUDA installation
nvcc --version
nvidia-smi

# --- 3. Install Python and Dependencies for FAISS and ONNX ---
# Install Python 3 and pip if not already installed
sudo apt install python3-pip python3-dev libopenblas-dev liblapack-dev

# Install FAISS (for vector search) and ONNX runtime (for model inference)
pip3 install faiss-gpu
pip3 install onnx onnxruntime

# --- 4. Install Monitoring Tools for CPU and GPU Health ---
# Install lm-sensors to monitor CPU temperature (ensure it's installed)
sudo apt install lm-sensors

# Run sensors to detect hardware
sudo sensors-detect

# Install `nvtop` to monitor GPU utilization in real-time (optional but recommended)
sudo apt install nvtop

# --- 5. Install Julia Packages for AI Benchmarks ---
# Start Julia and install the required packages
julia

# In Julia's REPL, run:
using Pkg
Pkg.add("CUDA")                # For GPU computations with CUDA
Pkg.add("ONNXRuntime")         # For loading and running ONNX models
Pkg.add("GraphNeuralNetworks")  # For working with Graph Neural Networks
Pkg.add("PythonCall")          # For Python-Julia interoperability (e.g., FAISS)

# Exit Julia's REPL after installation
exit()

# --- 6. Optional: Install Swap Space (For Memory Management) ---
# Create a swap file (16GB in this example, adjust as needed)
sudo fallocate -l 16G /swapfile

# Set permissions and make it usable as swap space
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# To make swap permanent, add it to /etc/fstab
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# --- 7. Monitor Your System (Optional) ---
# Monitor GPU usage with `nvidia-smi` (real-time)
watch -n 0.5 nvidia-smi

# Or use `nvtop` for detailed GPU statistics (real-time)
nvtop
