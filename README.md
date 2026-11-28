# 🎵 Vocal Singing Assistant (VSA)

A transformer-based model that identifies singing errors, predicts the intended melody, and gives personalized feedback.

Upload or record a singing clip, and VSA will:

- Extract your pitch (F0) from the audio
- Predict the target melody with a transformer model
- Show a graph comparing what you sang to the predicted melody
- Generate written feedback on how to improve
- Let you download the audio with the corrected pitch

<!-- Add a screenshot or demo link here -->
<!-- ![VSA screenshot](docs/screenshot.png) -->

---

## Features

- Upload audio files (WAV, MP3, etc.)
- Record directly from your microphone
- Melody comparison graph (sung vs. predicted)
- AI-generated feedback (optional, uses the OpenAI API)
- Download processed audio with corrected F0
- Mobile-friendly responsive design

---

## Project Structure

```
VocalSingingAssistant/
├── backend/          # FastAPI server and model code
├── frontend/         # Web interface (static HTML)
├── scripts/          # Helper scripts
├── requirements.txt  # Python dependencies
├── start_server.py   # Starts the backend
└── .env              # Local settings (never commit this)
```

---

## Quick Start

### 1. Download the model

Download the trained model and place it in the project root (or anywhere, then set `CHECKPOINT_PATH` below):

- **Trained model (`epoch_50.pt`):** https://drive.google.com/file/d/1STMPBxQ2d0Kujq2E450fsqFMsz3_X8gi/view?usp=drive_link
- **Extracted features:** https://drive.google.com/file/d/1_UM4LC2_cZ0Dl7EKbaH9wyrG1N1kx4Qg/view?usp=drive_link

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For best pitch-replacement quality, also install `pyworld`:

```bash
pip install pyworld
```

Without it, a simpler pitch-shift method is used.

### 3. Configure environment

Create a file named `.env` in the project root:

```
CHECKPOINT_PATH=epoch_50.pt
OPENAI_API_KEY=your_key_here
```

- `CHECKPOINT_PATH`: path to the downloaded `.pt` model file
- `OPENAI_API_KEY`: optional, only needed for AI-written feedback. Get one at https://platform.openai.com/api-keys

> **Never commit your `.env` file.** Make sure `.env` is listed in `.gitignore`.

### 4. Start the backend

```bash
python start_server.py
```

Or run it manually:

```bash
uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
```

The server runs at `http://localhost:8000`.

### 5. Open the frontend

```bash
cd frontend
python -m http.server 8080
```

Then open `http://localhost:8080` in your browser.

---

## Usage

1. Click **Upload Audio** and choose a file, or click **Record Audio** to sing into your microphone.
2. Wait for processing.
3. View the melody comparison graph and feedback.
4. Click **Download Processed Audio** to get the version with corrected pitch.

---

## API Endpoints

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| `POST` | `/api/process` | Process audio, return graph data and feedback |
| `POST` | `/api/replace_f0` | Replace F0 and return the processed audio file |
| `GET`  | `/api/health` | Health check |

---

## Deployment

The frontend and backend deploy separately.

**Frontend (Vercel):**

1. Import the repo into Vercel.
2. Set the Root Directory to `frontend`.
3. Framework preset: **Other**. No build command needed.

**Backend (Render, Railway, Fly.io, or Hugging Face Spaces):**

The backend uses PyTorch and audio libraries that are too large for Vercel's serverless functions, so it needs a host that runs a full Python server.

- Start command: `uvicorn backend.api:app --host 0.0.0.0 --port $PORT`
- Set `CHECKPOINT_PATH` and `OPENAI_API_KEY` as environment variables in your host's dashboard
- Make the `.pt` model file available on the server (download it at startup or host it on Hugging Face Hub)
- Allow your frontend's URL in the backend's CORS settings

**Then connect them:** in `frontend/index.html`, set `API_URL` to your deployed backend URL.

---

## Troubleshooting

**Backend won't start**
- Check that the model file exists, or that `CHECKPOINT_PATH` points to it
- Check that port 8000 isn't already in use
- Re-run `pip install -r requirements.txt`

**Frontend can't connect to the backend**
- Make sure the backend is running
- Check the browser console for CORS errors
- Make sure `API_URL` in `frontend/index.html` matches where the backend is running

**AI feedback not working**
- Check that `OPENAI_API_KEY` is set in `.env`
- This feature is optional. The app works without it.

---

## License

MIT. See [LICENSE](LICENSE).



