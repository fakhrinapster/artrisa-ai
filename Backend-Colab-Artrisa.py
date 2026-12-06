# BACKEND COLAB - ARTRISA AI - MODE MENTAH, NO SENSOR, SESUAI RISET
# Paste ini di Colab, 1 kotak aja, klik Play
# Jangan pakai backend dari Claude yang safety_checker aktif, pakai yang ini yang None

# LANGKAH 1 - Install (1 kotak, tunggu 1 menit)
# !pip install -q fastapi uvicorn pyngrok diffusers transformers accelerate

# LANGKAH 2 - Jalankan API (1 kotak, biarin Executing terus)
# Paste semua kode di bawah ini di 1 kotak baru, klik Play, tunggu sampai muncul API URL

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
import torch, base64, io, random
from pydantic import BaseModel
from PIL import Image
from pyngrok import ngrok

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Model - Realistic Vision V5.1 - sama kayak yang sudah jalan tadi
pipe_txt = StableDiffusionPipeline.from_pretrained("SG161222/Realistic_Vision_V5.1_noVAE", torch_dtype=torch.float16)
pipe_txt = pipe_txt.to("cuda")
pipe_txt.safety_checker = None  # <-- INI YANG PENTING, MODE MENTAH, NO SENSOR, SESUAI RISET

pipe_img = StableDiffusionImg2ImgPipeline.from_pretrained("SG161222/Realistic_Vision_V5.1_noVAE", torch_dtype=torch.float16)
pipe_img = pipe_img.to("cuda")
pipe_img.safety_checker = None  # <-- INI JUGA None

class Req(BaseModel):
    prompt: str
    negative_prompt: str = "ugly, deformed, distorted face, extra fingers, blurry"
    width: int = 1024
    height: int = 1024
    num_variations: int = 2
    steps: int = 30
    guidance_scale: float = 7.5
    seed: int | None = None
    mode: str = "txt"
    strength: float = 0.7
    ref_image: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "model": "Realistic_Vision_V5.1_noVAE", "safety_checker": "None - mode mentah"}

@app.post("/generate")
def generate(req: Req):
    images = []
    seeds = []
    for i in range(req.num_variations):
        s = req.seed if req.seed is not None else random.randint(0, 999999)
        seeds.append(s)
        gen = torch.Generator(device="cuda").manual_seed(s)
        if req.mode == "img" and req.ref_image:
            # ref_image dari frontend adalah data:image/png;base64,...
            b64 = req.ref_image.split(",")[1] if "," in req.ref_image else req.ref_image
            init = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((req.width, req.height))
            img = pipe_img(req.prompt, image=init, strength=req.strength, negative_prompt=req.negative_prompt, num_inference_steps=req.steps, guidance_scale=req.guidance_scale, generator=gen).images[0]
        else:
            img = pipe_txt(req.prompt, width=req.width, height=req.height, negative_prompt=req.negative_prompt, num_inference_steps=req.steps, guidance_scale=req.guidance_scale, generator=gen).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        images.append(base64.b64encode(buf.getvalue()).decode())
    return {"images": images, "seeds": seeds}

# GANTI TOKEN NGROK KAMU DI SINI - daftar gratis di ngrok.com, copy token-nya
ngrok.set_auth_token("3N6AD4VOGNx0Jpfh2PxlW2gqeuT_27q5GkzssWG5PKfNLKLPU")
public_url = ngrok.connect(8000)
print("=== API URL - COPY INI KE index.html ===")
print(public_url)
print("========================================")
import uvicorn
uvicorn.run(app, port=8000)
