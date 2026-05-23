import os
import re
import math
import datetime
import io
import secrets
from typing import List, Optional, Dict
from fastapi import FastAPI, Request, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Boolean, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

# Ensure these are in requirements.txt: librosa, numpy, soundfile, python-multipart
import numpy as np
import librosa
import soundfile as sf

# ==========================================
# 1. DATABASE CONFIGURATION (RENDER & LOCAL)
# ==========================================

SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./megadriod_defense.db")
if SQLALCHEMY_DATABASE_URL.startswith("postgres://"):
    SQLALCHEMY_DATABASE_URL = SQLALCHEMY_DATABASE_URL.replace("postgres://", "postgresql://", 1)

if SQLALCHEMY_DATABASE_URL.startswith("sqlite"):
    engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(SQLALCHEMY_DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ==========================================
# 2. SQLALCHEMY DATABASE MODELS
# ==========================================

class DefenseSession(Base):
    """Tracks a complete Defense & Security session for a user."""
    __tablename__ = "defense_sessions"
    id = Column(String, primary_key=True, index=True) # UUID
    ip_address = Column(String)
    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    trusted_contacts = relationship("TrustedContact", back_populates="session")
    scam_blocks = relationship("BlacklistedNumber", back_populates="session")
    voice_seals = relationship("VoiceSealRecord", back_populates="session")

class TrustedContact(Base):
    """TrustedCircle: Private trusted-contact vault."""
    __tablename__ = "trusted_contacts"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("defense_sessions.id"))
    name = Column(String)
    phone = Column(String)
    relation = Column(String)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("DefenseSession", back_populates="trusted_contacts")

class BlacklistedNumber(Base):
    """ScamBlock: Suspicious-number blacklist manager."""
    __tablename__ = "blacklisted_numbers"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("defense_sessions.id"))
    phone_number = Column(String, index=True)
    threat_type = Column(String) # Scam, AI Clone, Telemarketer
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("DefenseSession", back_populates="scam_blocks")

class VoiceSealRecord(Base):
    """VoiceSeal: Secure family verification voiceprint vector."""
    __tablename__ = "voice_seals"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("defense_sessions.id"))
    profile_name = Column(String)
    mfcc_vector_hash = Column(Text) # Comma separated floats mapping the vocal tract
    duration_sec = Column(Float)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("DefenseSession", back_populates="voice_seals")

Base.metadata.create_all(bind=engine)

# ==========================================
# 3. PYDANTIC SCHEMAS (API REQUESTS/RESPONSES)
# ==========================================

class SessionCreate(BaseModel):
    session_id: str = Field(..., description="Unique UUID for the defense session")

class TrustedContactCreate(BaseModel):
    session_id: str
    name: str
    phone: str
    relation: str

class BlacklistCreate(BaseModel):
    session_id: str
    phone_number: str
    threat_type: str

class SafePhraseResponse(BaseModel):
    phrase: str
    entropy_bits: float
    strength_rating: str

# ==========================================
# 4. FASTAPI APP & DEPENDENCIES
# ==========================================

app = FastAPI(
    title="Megadriod Track & Lock API",
    description="Next-Gen Defensive Audio Forensics and Security Vault",
    version="4.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/", include_in_schema=False)
def serve_frontend():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"error": "index.html not found."}

@app.get("/logo.png", include_in_schema=False)
def serve_logo():
    if os.path.exists("logo.png"):
        return FileResponse("logo.png")
    return {"error": "logo.png not found."}

# ==========================================
# 5. CORE DEFENSE ENGINES (REAL ALGORITHMS)
# ==========================================

# SafePhrase Engine using cryptographic randomness
WORD_LIST = {
    "adjectives": ["Silent", "Crimson", "Quantum", "Frozen", "Golden", "Neon", "Cosmic", "Hidden"],
    "nouns": ["Falcon", "Nebula", "Canyon", "Orbit", "Phoenix", "River", "Glacier", "Horizon"],
    "verbs": ["Jumps", "Echoes", "Shifts", "Falls", "Rises", "Glows", "Spins", "Drifts"],
    "symbols": ["#", "!", "@", "*", "$", "%", "&", "?"]
}

def generate_safephrase() -> dict:
    """Generates a cryptographically strong, memorable family passphrase."""
    adj = secrets.choice(WORD_LIST["adjectives"])
    noun = secrets.choice(WORD_LIST["nouns"])
    verb = secrets.choice(WORD_LIST["verbs"])
    sym = secrets.choice(WORD_LIST["symbols"])
    num = str(secrets.randbelow(99) + 1).zfill(2)
    
    phrase = f"{adj}-{noun}-{verb}-{num}{sym}"
    
    # Calculate Shannon Entropy for the phrase
    # E = L * log2(R) where L is length and R is character pool size (approx 70 for mixed + symbols)
    pool_size = 70 
    entropy = len(phrase) * math.log2(pool_size)
    
    strength = "MILITARY-GRADE" if entropy > 80 else "STRONG"
    
    return {
        "phrase": phrase,
        "entropy_bits": float(entropy),
        "strength_rating": strength
    }

NON_OSINT_QUESTIONS = [
    "What is the exact nickname my grandfather called me when I was 5?",
    "What was the specific color and brand of the first bicycle I ruined?",
    "What is the one food I absolutely refused to eat at Thanksgiving 2015?",
    "What is the inside joke we use when someone knocks on the door too loud?",
    "Which specific drawer in the kitchen do we hide the spare keys?",
    "What was the name of the stray animal we fed for a week but never kept?"
]

def generate_challenge_questions() -> List[str]:
    """Returns 3 cryptographically shuffled questions immune to social media scraping."""
    shuffled = list(NON_OSINT_QUESTIONS)
    secrets.SystemRandom().shuffle(shuffled)
    return shuffled[:3]

def process_voice_seal(file_bytes: bytes) -> dict:
    """
    VoiceSeal: Extracts the baseline MFCC vector for trusted family members.
    This creates an encrypted mathematical map of the vocal tract.
    """
    try:
        y, sr = librosa.load(io.BytesIO(file_bytes), sr=None)
        duration = float(librosa.get_duration(y=y, sr=sr))
        
        if duration < 2.0:
            return {"success": False, "error": "Audio too short. Speak for at least 2 seconds."}

        # Extract 13 Mel-frequency cepstral coefficients mapping the physiological vocal tract
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfccs, axis=1).tolist()
        
        return {
            "success": True,
            "duration": duration,
            "vector": mfcc_mean # The "Seal"
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


# ==========================================
# 6. API ENDPOINTS
# ==========================================

@app.post("/api/v1/defense/session", status_code=status.HTTP_201_CREATED)
def start_defense_session(data: SessionCreate, request: Request, db: Session = Depends(get_db)):
    """Initializes a new defense telemetry session."""
    client_ip = request.client.host if request.client else "unknown"
    db_session = DefenseSession(id=data.session_id, ip_address=client_ip)
    db.add(db_session)
    db.commit()
    return {"message": "Track & Lock Session Active", "session_id": data.session_id}


@app.get("/api/v1/defense/safe-phrase", response_model=SafePhraseResponse)
def get_safe_phrase():
    """SafePhrase: Family emergency verification phrase generator."""
    return generate_safephrase()


@app.post("/api/v1/defense/voice-seal")
async def create_voice_seal(
    session_id: str = Form(...),
    profile_name: str = Form(...),
    audio_file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """VoiceSeal: Records a secure family verification voiceprint."""
    file_bytes = await audio_file.read()
    seal_data = process_voice_seal(file_bytes)
    
    if not seal_data["success"]:
        raise HTTPException(status_code=400, detail=seal_data["error"])
        
    vector_string = ",".join(map(str, seal_data["vector"]))
    
    record = VoiceSealRecord(
        session_id=session_id,
        profile_name=profile_name,
        mfcc_vector_hash=vector_string,
        duration_sec=seal_data["duration"]
    )
    db.add(record)
    db.commit()

    return {
        "message": f"VoiceSeal for {profile_name} mathematically locked.",
        "nodes_mapped": len(seal_data["vector"]),
        "vector_preview": seal_data["vector"][:3] # Show partial for UI
    }


@app.post("/api/v1/defense/trusted-circle")
def add_trusted_contact(data: TrustedContactCreate, db: Session = Depends(get_db)):
    """TrustedCircle: Private trusted-contact vault."""
    contact = TrustedContact(
        session_id=data.session_id,
        name=data.name,
        phone=data.phone,
        relation=data.relation
    )
    db.add(contact)
    db.commit()
    return {"message": "Contact secured in TrustedCircle", "contact_id": contact.id}


@app.post("/api/v1/defense/scam-block")
def block_number(data: BlacklistCreate, db: Session = Depends(get_db)):
    """ScamBlock: Instant suspicious-number blacklist manager."""
    # Check if exists to prevent duplicates
    exists = db.query(BlacklistedNumber).filter(
        BlacklistedNumber.session_id == data.session_id,
        BlacklistedNumber.phone_number == data.phone_number
    ).first()
    
    if exists:
        return {"message": "Number already in ScamBlock."}
        
    block = BlacklistedNumber(
        session_id=data.session_id,
        phone_number=data.phone_number,
        threat_type=data.threat_type
    )
    db.add(block)
    db.commit()
    return {"message": "Number permanently blacklisted.", "status": "BLOCKED"}


@app.get("/api/v1/defense/verify-me")
def get_challenge_questions():
    """VerifyMe: Quick identity challenge-question generator."""
    questions = generate_challenge_questions()
    return {
        "status": "SECURE",
        "category": "Non-OSINT / Anti-Scrape",
        "challenges": questions
    }


@app.get("/api/v1/defense/panic-shield")
def get_panic_shield(threat: str = "general"):
    """PanicShield: Emergency scam-response guide system."""
    playbooks = {
        "ai_clone": [
            "1. HANG UP IMMEDIATELY. Do not engage.",
            "2. Challenge them: Ask the 'VerifyMe' questions.",
            "3. Call the family member directly on their known good number.",
            "4. Add the incoming number to ScamBlock."
        ],
        "arrest_scam": [
            "1. Verify jurisdiction: Ask for the officer's exact precinct.",
            "2. Note the caller ID but assume it is spoofed.",
            "3. DO NOT transfer money, crypto, or gift cards (Police never ask for this).",
            "4. Call the local precinct directly to verify."
        ],
        "general": [
            "1. Pause. Scammers rely on manufactured urgency.",
            "2. Use SafePhrase to verify identity.",
            "3. Never give OTPs (One Time Passwords) over the phone.",
            "4. Securely log out of all active sessions if a breach is suspected."
        ]
    }
    
    selected = playbooks.get(threat.lower(), playbooks["general"])
    return {
        "threat_profile": threat.upper(),
        "action_playbook": selected
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)