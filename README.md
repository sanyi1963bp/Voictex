# 🎙️ Voicetex v2 – Magyar Diktálóprogram

**Valós idejű magyar beszédfelismerés + önjavító tanulás**  
faster-whisper · Silero VAD · LoRA finomhangolás · sötét mód

---

## Mi ez?

A Voicetex egy asztali diktálóprogram, amely:

- **Magyar szöveget** ír le mikrofon bemenetről, valós időben
- **Automatikusan beilleszti** a szöveget oda ahol a kurzor áll (pl. böngésző, Word, e-mail)
- **Folyamatosan tanul** – minden átírásból adatot gyűjt, és ha összegyűlik elég jó minőségű pár, a háttérben LoRA finomhangolással fejleszti magát
- **Push-to-Talk (PTT)** és **VAD mód** (hangaktivitás-alapú automatikus felvétel) is elérhető

---

## Főbb funkciók

| Funkció | Leírás |
|---|---|
| 🎤 PTT felvétel | CTRL+WIN lenyomva tartva rögzít, elengedésre átír |
| 🤖 VAD mód | Automatikusan felismeri amikor beszélsz, nincs gombnyomás |
| 🧠 Auto-tanulás | Bizalomszűrővel gyűjt párokat, 15 után automatikusan tanít |
| 📋 Auto-beillesztés | Ctrl+V a kurzor helyére, vágólap visszaállítással |
| 💾 Kézi tanítás | Whisper tippet javíthatsz, abból tanul |
| 🚀 Kötegelt tanítás | Hosszú hanganyag + kézirat alapján tömeges finomhangolás |
| 🌙 Sötét mód | Teljes sötét téma, lebegő HUD overlay |
| 💬 Részletes tooltipek | Minden vezérlőhöz súgó buborék |

---

## Rendszerkövetelmények

- Python 3.10+
- Windows 10/11 (a `keyboard` könyvtár miatt)
- 8 GB RAM minimum (16 GB ajánlott)
- GPU opcionális (CUDA) – CPU-n is fut, de lassabban

---

## Telepítés

```bash
pip install faster-whisper silero-vad sounddevice scipy numpy torch
pip install transformers datasets peft keyboard pyttsx3
pip install librosa soundfile num2words
```

> **Megjegyzés:** A modell (~3 GB) az első indításkor tölt le automatikusan a HuggingFace-ről.

---

## Indítás

```bash
python voicetex_v2.py
```

---

## Használat

### Push-to-Talk (PTT)
1. Tartsd lenyomva a **CTRL+WIN** billentyűket
2. Mondd amit diktálni szeretnél
3. Engedd el → a szöveg megjelenik és beillesztődik

### VAD mód (automatikus)
1. Kattints a **🤖 VAD mód: KI** gombra
2. Csak beszélj – az app magától felismeri a hangot és leírja

### Auto-tanulás
- Alapból **be van kapcsolva** (🧠 Auto-tanulás jelölőnégyzet)
- A `📦 X/15` számláló mutatja hány jó pár gyűlt össze
- 15 pár után a háttérben automatikusan elindul a LoRA tanítás

### Kézi tanítás / javítás
1. Ha a Whisper valamit rosszul ír le, javítsd ki a „Javítás" mezőben
2. Nyomd meg a **💾 Tanulás** gombot

---

## Beállítható konstansok (fájl tetején)

```python
FW_MODEL_NAME       = "large-v2"   # faster-whisper modell ("large-v2" vagy "large-v3")
AUTO_TANULAS_KUSZOB = -0.55        # bizalomküszöb (0=tökéletes, -1=bizonytalan)
AUTO_TANULAS_KOTEG  = 15           # ennyi pár után tanít automatikusan
VAD_KUSZOB          = 0.45         # VAD érzékenység
VAD_CSEND_MS        = 900          # ennyi ms csend után áll meg a felvétel
```

---

## Mentett fájlok helye

```
./tanito_adatok/        – rögzített hangfájlok és auto-tanulás queue
./whisper_lora_magyar/  – LoRA adapter súlyok
./whisper_ct2_magyar/   – CTranslate2 konvertált egyedi modell
./voicetex_backups/     – automatikus zip mentések
```

---

## Technológiák

- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) – CTranslate2 alapú gyors Whisper
- [Silero VAD](https://github.com/snakers4/silero-vad) – hangaktivitás-felismerés
- [PEFT / LoRA](https://github.com/huggingface/peft) – hatékony finomhangolás
- [Tkinter](https://docs.python.org/3/library/tkinter.html) – GUI
- [sounddevice](https://python-sounddevice.readthedocs.io/) – mikrofon kezelés

---

## Licenc

MIT License – szabadon felhasználható, módosítható, terjeszthető.
