import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File
import torch
import nemo.collections.asr as nemo_asr

app = FastAPI()

# Load the model on GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model to {device}...")
model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2")
model.to(device)
model.eval()

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    temp_filename = f"{uuid.uuid4()}_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # NeMo transcribe expects a list of file paths
        transcriptions = model.transcribe([temp_filename], batch_size=1)
        
        # Parakeet-TDT returns text (and optionally timestamps)
        # For simple POST, we return the text string
        text = transcriptions[0] if isinstance(transcriptions[0], str) else transcriptions[0][0]
        
        return {"text": text}
    finally:
        # Clean up the file
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)