# PyTorch MCP Learning

A CIFAR-10 image classifier exposed as an MCP server, so Claude Desktop can classify images using a locally trained PyTorch model.

## Setup

### 1. Install dependencies
```bash
pip install torch torchvision mcp python-dotenv pillow
```

### 2. Configure environment
Copy the example env file and fill in your path:
```bash
cp .env.example .env
```
Edit `.env`:
```
MODEL_PATH=C:\your\path\to\cifar_model.pth
```

### 3. Train the model
```bash
python learn.py
```
This downloads CIFAR-10 and trains a CNN for 20 epochs, saving `cifar_model.pth`.

### 4. Configure Claude Desktop
Add to your `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "cifar-classifier": {
      "command": "python",
      "args": ["C:\\your\\path\\to\\server.py"]
    }
  }
}
```

### 5. Restart Claude Desktop
The `classify_image` tool will be available. Ask Claude to classify any image by its absolute path.

## Classes
The model can classify: plane, car, bird, cat, deer, dog, frog, horse, ship, truck

> **Note:** Expect ~70% accuracy on real-world images — cats and dogs are notoriously easy to confuse at 32x32 resolution!
