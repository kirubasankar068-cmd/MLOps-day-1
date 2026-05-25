import os
from flask import Flask, request, jsonify
import torch
import torch.nn as nn

# 1. Initialize the Flask Application
app = Flask(__name__)

# 2. Define the Model Architecture (Must match your training architecture)
class FeedForwardNN(nn.Module):
    def __init__(self, input_size=10, hidden_size=16, num_classes=2):
        super(FeedForwardNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

# 3. Load your trained model weights safely
INPUT_SIZE = 10
model = FeedForwardNN(input_size=INPUT_SIZE)

MODEL_PATH = "model.pth"
if os.path.exists(MODEL_PATH):
    # Load weights if they exist
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    print(f"--> Successfully loaded trained weights from {MODEL_PATH}")
else:
    print(f"--> {MODEL_PATH} not found. Running inference with randomized weights.")

model.eval() # Set model to evaluation mode

# 4. Create an API endpoint for Predictions
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing "features" key in JSON body'}), 400
            
        features = data['features']
        
        # Validate input length
        if len(features) != INPUT_SIZE:
            return jsonify({'error': f'Expected {INPUT_SIZE} features, got {len(features)}'}), 400

        # Convert input array into a PyTorch Tensor
        input_tensor = torch.tensor([features], dtype=torch.float32)
        
        # Make the prediction (Turn off gradients for speed/memory efficiency)
        with torch.no_grad():
            outputs = model(input_tensor)
            # Get the index of the highest probability class
            _, predicted_class = torch.max(outputs, 1)
            prediction = predicted_class.item()

        # Return the result as JSON
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'raw_outputs': outputs.tolist()[0]
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 5. Run the server
if __name__ == '__main__':
    # Runs locally on http://127.0.0.1:5000
    app.run(host='0.0.0.0', port=5000, debug=True)