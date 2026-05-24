import os
import sys
import time
import queue
import threading
import re
import zipfile
import subprocess
import shutil
import numpy as np
import scipy.io.wavfile as wav
import torch
import tkinter as tk
from tkinter import messagebox, ttk, filedialog

# ── Opcionális függőségek ─────────────────────────────────────────────────────

try:
    import sounddevice as sd
    MIKROFON_ELERHETO = True
except Exception:
    MIKROFON_ELERHETO = False

try:
    import pyttsx3
    TTS_ELERHETO = True
except Exception:
    TTS_ELERHETO = False

try:
    import librosa
    import soundfile as sf
    DARABOLO_ELERHETO = True
except Exception:
    DARABOLO_ELERHETO = False

try:
    from num2words import num2words
    NUM2WORDS_ELERHETO = True
except Exception:
    NUM2WORDS_ELERHETO = False

try:
    import keyboard
    KEYBOARD_ELERHETO = True
except Exception:
    KEYBOARD_ELERHETO = False

# ── Gyors inferencia: faster-whisper ─────────────────────────────────────────
try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_ELERHETO = True
except Exception:
    FASTER_WHISPER_ELERHETO = False

# ── VAD: Silero hangaktivitás-felismerés ──────────────────────────────────────
try:
    from silero_vad import load_silero_vad, VADIterator
    SILERO_VAD_ELERHETO = True
except Exception:
    SILERO_VAD_ELERHETO = False

# ── LoRA tanítás (HuggingFace / PEFT) ────────────────────────────────────────
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import Dataset
from peft import LoraConfig, get_peft_model, PeftModel

# ── BEÁLLÍTÁSOK ───────────────────────────────────────────────────────────────
MINTAVETELI_FREKVENCIA = 16000
MODEL_NAME             = "openai/whisper-large-v3"
FW_MODEL_NAME          = "large-v2"          # large-v2=80 mel, large-v3=128 mel (cache-hiba miatt v2!)
LORA_OUTPUT_DIR        = "./whisper_lora_magyar"
CT2_MODEL_DIR          = "./whisper_ct2_magyar"   # konvertált, gyors modell
DATASET_DIR            = "./tanito_adatok"
BACKUP_DIR             = "./voicetex_backups"

# VAD hangolás
VAD_KUSZOB             = 0.45   # érzékenység (0–1, kisebb = érzékenyebb)
VAD_CSEND_MS           = 900    # ennyi ms csend után áll meg a felvétel
VAD_PADDING_MS         = 120    # rövid puffer a szavak elejére/végére

# Passzív önjavító tanulás
AUTO_TANULAS_KUSZOB    = -0.55  # avg_logprob küszöb (0=tökéletes, -1=bizonytalan)
AUTO_TANULAS_KOTEG     = 15     # ennyi jó pár összegyűlése után tanít automatikusan
AUTO_QUEUE_FILE        = "./tanito_adatok/auto_queue.json"


# ─────────────────────────────────────────────────────────────────────────────
#  SEGÉDFÜGGVÉNYEK
# ─────────────────────────────────────────────────────────────────────────────

def szoveg_normalizalas(szoveg):
    szoveg = szoveg.lower().strip()
    szoveg = re.sub(r'[.,;:!?\-"()""„"«»—_]', ' ', szoveg)
    if NUM2WORDS_ELERHETO:
        szamok = re.findall(r'\d+', szoveg)
        for szam in sorted(szamok, key=len, reverse=True):
            try:
                betus_szam = num2words(int(szam), lang='hu')
                szoveg = szoveg.replace(szam, " " + betus_szam + " ")
            except Exception:
                pass
    szoveg = re.sub(r'\s+', ' ', szoveg).strip()
    return szoveg


def hasonlosag_arány(s1, s2):
    s1, s2 = szoveg_normalizalas(s1), szoveg_normalizalas(s2)
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    import difflib
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def gep_beszel_magyarul(szoveg):
    """Magyar TTS – háttérszálon."""
    if not TTS_ELERHETO:
        return
    def _run():
        try:
            engine = pyttsx3.init()
            for voice in engine.getProperty('voices'):
                v_name, v_id = voice.name.lower(), voice.id.lower()
                if any(k in v_name or k in v_id for k in ("hungary", "szabolcs", "aniko")):
                    engine.setProperty('voice', voice.id)
                    break
            engine.setProperty('rate', 155)
            engine.setProperty('volume', 0.9)
            engine.say(szoveg)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS hiba: {e}")
    threading.Thread(target=_run, daemon=True).start()


def lora_automatikus_mentes():
    """LoRA adapter mappa → zip biztonsági mentés."""
    if not os.path.exists(LORA_OUTPUT_DIR):
        return
    try:
        os.makedirs(BACKUP_DIR, exist_ok=True)
        zip_nev = os.path.join(BACKUP_DIR, f"lora_backup_{time.strftime('%Y%m%d_%H%M%S')}.zip")
        with zipfile.ZipFile(zip_nev, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(LORA_OUTPUT_DIR):
                for f in files:
                    p = os.path.join(root, f)
                    zipf.write(p, os.path.relpath(p, os.path.dirname(LORA_OUTPUT_DIR)))
        print(f"✅ Biztonsági mentés: {zip_nev}")
    except Exception as e:
        print(f"⚠️ Mentési hiba: {e}")


def lora_merge_es_ct2_konvertalas(log_fn=print):
    """
    LoRA adapter beolvasztása az alap modellbe, majd konverzió
    CTranslate2 formátumba a faster-whisper számára.
    Visszatér True-val, ha sikerült.
    """
    if not os.path.exists(os.path.join(LORA_OUTPUT_DIR, "adapter_config.json")):
        log_fn("ℹ️ Nincs LoRA adapter, alap modell marad aktív.")
        return False

    merged_dir = "./whisper_merged_temp"
    try:
        log_fn("🔀 LoRA súlyok beolvasztása az alap modellbe...")
        alap = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
        peft_m = PeftModel.from_pretrained(alap, LORA_OUTPUT_DIR)
        merged = peft_m.merge_and_unload()
        merged.save_pretrained(merged_dir)
        proc = WhisperProcessor.from_pretrained(MODEL_NAME)
        proc.save_pretrained(merged_dir)
        del alap, peft_m, merged
        import gc; gc.collect()

        log_fn("⚙️ CTranslate2 konverzió (int8 kvantálás)...")
        quant = "float16" if torch.cuda.is_available() else "int8"
        if os.path.exists(CT2_MODEL_DIR):
            shutil.rmtree(CT2_MODEL_DIR)

        result = subprocess.run(
            [
                "ct2-transformers-converter",
                "--model", merged_dir,
                "--output_dir", CT2_MODEL_DIR,
                "--quantization", quant,
                "--force"
            ],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr[:300])

        log_fn("✅ CT2 konverzió sikeres – faster-whisper betölti az egyedi modellt.")
        return True
    except FileNotFoundError:
        log_fn("⚠️ ct2-transformers-converter nem található. Telepítsd: pip install ctranslate2")
        return False
    except Exception as e:
        log_fn(f"⚠️ Konverzió hiba: {e}")
        return False
    finally:
        if os.path.exists(merged_dir):
            shutil.rmtree(merged_dir)


def hatter_tanitas_process(hang_utvonal, javitott_szoveg, device):
    """Egyetlen minta LoRA finomhangolása."""
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language="hungarian", task="transcribe")
    sr, audio_np = wav.read(hang_utvonal)
    audio_np = audio_np.astype(np.float32) / 32767.0

    features = processor(audio_np, sampling_rate=MINTAVETELI_FREKVENCIA).input_features[0]
    labels   = processor.tokenizer(javitott_szoveg).input_ids

    dataset = Dataset.from_list([{"input_features": features.tolist(), "labels": labels}])

    alap = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    if os.path.exists(os.path.join(LORA_OUTPUT_DIR, "adapter_config.json")):
        model = PeftModel.from_pretrained(alap, LORA_OUTPUT_DIR, is_trainable=True).to(device)
    else:
        cfg   = LoraConfig(r=8, lora_alpha=32, target_modules=["q_proj","v_proj"],
                           lora_dropout=0.05, bias="none")
        model = get_peft_model(alap, cfg).to(device)

    def collator(features):
        bf = [{"input_features": torch.tensor(f["input_features"])} for f in features]
        bl = [{"input_ids":      torch.tensor(f["labels"])}          for f in features]
        pf = processor.feature_extractor.pad(bf, return_tensors="pt")
        pl = processor.tokenizer.pad(bl, return_tensors="pt")
        lbl = pl["input_ids"].masked_fill(pl.attention_mask.ne(1), -100)
        return {"input_features": pf["input_features"], "labels": lbl}

    args = Seq2SeqTrainingArguments(
        output_dir=LORA_OUTPUT_DIR, per_device_train_batch_size=1,
        learning_rate=2e-4, max_steps=5, fp16=torch.cuda.is_available(),
        remove_unused_columns=False, label_names=["labels"], report_to="none"
    )
    Seq2SeqTrainer(
        args=args, model=model, train_dataset=dataset,
        data_collator=collator, tokenizer=processor.feature_extractor
    ).train()
    model.save_pretrained(LORA_OUTPUT_DIR)
    del model
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
#  TOOLTIP (SÚGÓ BUBORÉK) – sötét módban, részletes leírásokkal
# ─────────────────────────────────────────────────────────────────────────────

class ToolTip:
    """Egérrel való rámutatáskor részletes súgó buborékot jelenít meg (600 ms késéssel)."""
    def __init__(self, widget, text, delay=600, wrap=420):
        self.widget   = widget
        self.text     = text
        self.delay    = delay
        self.wrap     = wrap
        self.tip_win  = None
        self.after_id = None
        widget.bind("<Enter>",       self._schedule, add="+")
        widget.bind("<Leave>",       self._cancel,   add="+")
        widget.bind("<ButtonPress>", self._cancel,   add="+")

    def _schedule(self, event=None):
        self._cancel()
        self.after_id = self.widget.after(self.delay, self._show)

    def _cancel(self, event=None):
        if self.after_id:
            self.widget.after_cancel(self.after_id)
            self.after_id = None
        self._hide()

    def _show(self):
        if self.tip_win:
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip_win = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.attributes("-topmost", True)
        frame = tk.Frame(tw, background="#00adb5", padx=1, pady=1)
        frame.pack()
        tk.Label(
            frame, text=self.text, justify="left",
            background="#1e2a2b", foreground="#d0f0f0",
            font=("Helvetica", 9), wraplength=self.wrap,
            padx=10, pady=8, relief="flat"
        ).pack()

    def _hide(self):
        if self.tip_win:
            self.tip_win.destroy()
            self.tip_win = None



# ─────────────────────────────────────────────────────────────────────────────
#  FŐ ALKALMAZÁS
# ─────────────────────────────────────────────────────────────────────────────

class VoicetexApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Voicetex v2 – faster-whisper + VAD Edition")
        self.root.geometry("820x820")
        self.root.minsize(700, 700)

        # Sötét mód paletta
        self.BG_DARK  = "#121212"
        self.BG_PANEL = "#1e1e1e"
        self.FG_LIGHT = "#e0e0e0"
        self.FG_ACCENT= "#00adb5"
        self.BG_INPUT = "#252525"
        self.root.configure(bg=self.BG_DARK)

        # Állapotváltozók
        self.hang_sor             = queue.Queue()
        self.is_recording         = False
        self.hang_adatok          = []
        self.utolso_hang_utvonal  = ""
        self.record_start_time    = 0
        self.stop_factory_requested = False
        self.minden_eszkoz_lista  = []
        self.aktualis_vu_szint    = 0.0

        # VAD állapot
        self.vad_aktiv  = False   # VAD mód be/ki
        self.vad_beszel = False   # éppen beszél-e
        self.vad_model  = None    # Silero modell (betöltés után)

        self.auto_paste_var    = tk.BooleanVar(value=True)
        self.auto_tanulas_var  = tk.BooleanVar(value=True)
        self.auto_tanulas_fut  = False   # éppen tanít-e a háttérben
        self.auto_queue        = self._queue_betoltes()

        self._build_styles()
        self._build_ui()

        self.status_bar = tk.Label(
            self.root, text="⏳ Modell inicializálása...",
            bg=self.BG_PANEL, fg=self.FG_ACCENT,
            anchor="w", padx=6, pady=6, font=("Consolas", 9)
        )
        self.status_bar.pack(fill="x", side="bottom")

        threading.Thread(target=self.init_model, daemon=True).start()

    # ── Stílus ──────────────────────────────────────────────────────────────

    def _build_styles(self):
        s = ttk.Style()
        s.theme_use('default')
        s.configure(".",            background=self.BG_DARK,  foreground=self.FG_LIGHT)
        s.configure("TNotebook",    background=self.BG_DARK,  borderwidth=0)
        s.configure("TNotebook.Tab",background=self.BG_PANEL, foreground=self.FG_LIGHT,
                    padding=[12,6], font=("Helvetica",9,"bold"))
        s.map("TNotebook.Tab",
              background=[("selected", self.FG_ACCENT)],
              foreground=[("selected", "#ffffff")])
        s.configure("TLabelframe",       background=self.BG_PANEL, foreground=self.FG_ACCENT,
                    bordercolor="#333333", borderwidth=1)
        s.configure("TLabelframe.Label", background=self.BG_PANEL, foreground=self.FG_ACCENT,
                    font=("Helvetica",10,"bold"))
        s.configure("TLabel",    background=self.BG_PANEL, foreground=self.FG_LIGHT)
        s.configure("TEntry",    fieldbackground=self.BG_INPUT, foreground=self.FG_LIGHT, borderwidth=0)
        s.configure("TCombobox", fieldbackground=self.BG_INPUT, background=self.BG_PANEL,
                    foreground=self.FG_LIGHT)
        s.configure("TButton",   background=self.BG_INPUT, foreground=self.FG_LIGHT,
                    borderwidth=1, focuscolor=self.FG_ACCENT)
        s.map("TButton",
              background=[("active", self.FG_ACCENT)],
              foreground=[("active","#ffffff")])
        s.configure("Accent.TButton", background=self.FG_ACCENT, foreground="#ffffff",
                    font=("Helvetica",9,"bold"))
        s.map("Accent.TButton", background=[("active","#007a80")])
        s.configure("VAD.TButton", background="#1a4a1a", foreground="#00ff66",
                    font=("Helvetica",9,"bold"), borderwidth=1)
        s.map("VAD.TButton",
              background=[("active","#00cc44")],
              foreground=[("active","#ffffff")])
        s.configure("VADActive.TButton", background="#006622", foreground="#ffffff",
                    font=("Helvetica",9,"bold"))
        s.configure("VU.Horizontal.TProgressbar",
                    foreground="#00ff66", background="#00ff66",
                    troughcolor=self.BG_INPUT)
        self.style = s

    # ── UI felépítés ─────────────────────────────────────────────────────────

    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=10, pady=10)
        self.notebook = nb

        self.tab1 = ttk.Frame(nb, style="TNotebook")
        self.tab2 = ttk.Frame(nb, style="TNotebook")
        nb.add(self.tab1, text="🎤 Interaktív Diktálás")
        nb.add(self.tab2, text="🤖 Automata Kötegelt Tanítás")

        self._build_diktalo_tab()
        self._build_factory_tab()
        self._build_overlay()
        self.root.after(150, self._build_tooltips)


    # ── Passzív önjavító tanulás ──────────────────────────────────────────────

    def _queue_betoltes(self):
        """Auto-tanulás queue betöltése fájlból (vagy üres lista)."""
        try:
            import json
            if os.path.exists(AUTO_QUEUE_FILE):
                with open(AUTO_QUEUE_FILE, encoding="utf-8") as f:
                    q = json.load(f)
                print(f"[AUTO] Queue betöltve: {len(q)} pár", flush=True)
                return q
        except Exception as e:
            print(f"[AUTO] Queue betöltési hiba: {e}", flush=True)
        return []

    def _queue_mentes_fajlba(self):
        """Queue mentése JSON fájlba."""
        try:
            import json
            os.makedirs(DATASET_DIR, exist_ok=True)
            with open(AUTO_QUEUE_FILE, "w", encoding="utf-8") as f:
                json.dump(self.auto_queue, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[AUTO] Queue fájl mentési hiba: {e}", flush=True)

    def _auto_queue_mentes(self, wav_path, text, confidence):
        """Egy jó minőségű pár hozzáadása az auto-tanulás queue-hoz."""
        import json
        entry = {
            "wav":        wav_path,
            "text":       text,
            "confidence": round(confidence, 4),
            "timestamp":  int(time.time())
        }
        self.auto_queue.append(entry)
        self._queue_mentes_fajlba()
        n = len(self.auto_queue)
        print(f"[AUTO] Queue: {n}/{AUTO_TANULAS_KOTEG} – '{text[:40]}'", flush=True)
        # UI frissítés
        self.root.after(0, lambda: self.auto_queue_label.config(
            text=f"📦 {n}/{AUTO_TANULAS_KOTEG}",
            fg="#00ff66" if n >= AUTO_TANULAS_KOTEG else "#888888"
        ))
        self.root.after(0, lambda: self.log_status(
            f"🧠 Auto-queue: {n}/{AUTO_TANULAS_KOTEG} "
            f"(bizalom: {confidence:.2f})"
        ))
        # Ha elérte a köteg méretét → tanítás indítása
        if n >= AUTO_TANULAS_KOTEG and not self.auto_tanulas_fut:
            self.root.after(0, self._auto_tanitas_indit)

    def _auto_tanitas_indit(self):
        """Auto-tanítás elindítása a háttérben (főszálról hívva)."""
        if self.auto_tanulas_fut or self.is_recording:
            return
        if len(self.auto_queue) < AUTO_TANULAS_KOTEG:
            return
        self.auto_tanulas_fut = True
        self.auto_queue_label.config(text="🔄 Tanítás...", fg="#ffaa00")
        self.log_status("🧠 Auto-tanítás indul a háttérben...")
        koteg = self.auto_queue[:AUTO_TANULAS_KOTEG]
        threading.Thread(
            target=self._auto_tanitas_thread,
            args=(koteg,),
            daemon=True
        ).start()

    def _auto_tanitas_thread(self, koteg):
        """
        Háttérszálon: a queue első N párjára LoRA tanítás,
        majd CT2 konverzió és modell újratöltés.
        """
        try:
            print(f"[AUTO] Tanítás indul – {len(koteg)} pár", flush=True)
            self.root.after(0, lambda: self.log_status(
                f"🧠 Auto-tanítás: {len(koteg)} pár feldolgozása..."))

            del self.fw_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for i, par in enumerate(koteg, 1):
                wav_path = par["wav"]
                szoveg   = par["text"]
                if not os.path.exists(wav_path):
                    print(f"[AUTO] Hiányzó fájl, kihagyva: {wav_path}", flush=True)
                    continue
                self.root.after(0, lambda i=i: self.log_status(
                    f"🧠 Auto-tanítás: {i}/{len(koteg)}..."))
                print(f"[AUTO] Tanítás {i}/{len(koteg)}: {szoveg[:50]}", flush=True)
                hatter_tanitas_process(wav_path, szoveg, self.device)

            # Zip backup + CT2 konverzió
            lora_automatikus_mentes()
            lora_merge_es_ct2_konvertalas(self.log_status)
            self.load_active_model()

            # Sikeres tanítás után töröljük a feldolgozott párokat
            self.auto_queue = self.auto_queue[len(koteg):]
            self._queue_mentes_fajlba()
            n = len(self.auto_queue)

            print(f"[AUTO] Tanítás kész! Maradék queue: {n}", flush=True)
            self.root.after(0, lambda: self.auto_queue_label.config(
                text=f"📦 {n}/{AUTO_TANULAS_KOTEG}", fg="#888888"))
            self.root.after(0, lambda: self.log_status(
                "✅ Auto-tanítás kész – modell frissítve!"))
            gep_beszel_magyarul("Az automatikus tanítás sikeresen befejeződött.")

        except Exception as e:
            print(f"[AUTO] Tanítási hiba: {e}", flush=True)
            self.root.after(0, lambda m=str(e): self.log_status(
                f"⚠️ Auto-tanítás hiba: {m[:60]}"))
            try:
                self.load_active_model()
            except Exception:
                pass
        finally:
            self.auto_tanulas_fut = False

    def _build_diktalo_tab(self):
        panel = ttk.Frame(self.tab1, style="TNotebook")
        panel.pack(fill="both", expand=True)

        # ── Vezérlés panel ──────────────────────────────────────────────────
        ctrl = ttk.LabelFrame(panel, text=" Vezérlés és Mikrofon ")
        ctrl.pack(fill="x", padx=15, pady=10, ipady=5)

        dev_row = tk.Frame(ctrl, bg=self.BG_PANEL)
        dev_row.pack(fill="x", pady=(5,10))
        ttk.Label(dev_row, text="Bemenet:", font=("Helvetica",9,"bold")).pack(side="left", padx=5)
        self.device_combo = ttk.Combobox(dev_row, state="readonly", width=48)
        self.device_combo.pack(side="left", padx=5, fill="x", expand=True)

        btn_row = tk.Frame(ctrl, bg=self.BG_PANEL)
        btn_row.pack(fill="x", padx=5, pady=(0,8))

        # PTT gomb
        self.record_btn = ttk.Button(
            btn_row, text="🎤 PTT – Tartsd nyomva",
            command=self.toggle_recording, state="disabled",
            style="Accent.TButton"
        )
        self.record_btn.pack(side="left", padx=5)

        # VAD gomb
        self.vad_btn = ttk.Button(
            btn_row, text="🤖 VAD mód: KI",
            command=self.toggle_vad, state="disabled",
            style="VAD.TButton"
        )
        self.vad_btn.pack(side="left", padx=5)

        self.time_label = ttk.Label(btn_row, text="⏱ 0.0 mp", font=("Helvetica",10))
        self.time_label.pack(side="left", padx=10)

        self.hotkey_label = ttk.Label(
            btn_row, text="💡 PTT: CTRL+WIN",
            font=("Helvetica",9,"bold"), foreground="#00ff66"
        )
        self.hotkey_label.pack(side="right", padx=5)

        # ── VU méter ────────────────────────────────────────────────────────
        vu_frame = ttk.LabelFrame(panel, text=" Mikrofon szint (VU) ")
        vu_frame.pack(fill="x", padx=15, pady=5)
        self.vu_meter = ttk.Progressbar(
            vu_frame, orient="horizontal", mode="determinate",
            style="VU.Horizontal.TProgressbar"
        )
        self.vu_meter.pack(fill="x", expand=True, padx=5, pady=5)

        # ── Szöveg területek ────────────────────────────────────────────────
        txt = tk.Frame(panel, bg=self.BG_DARK)
        txt.pack(fill="both", expand=True, padx=15, pady=5)

        tk.Label(txt, text="Amit a Whisper hallott:",
                 font=("Helvetica",9,"bold"), fg=self.FG_ACCENT, bg=self.BG_DARK
                 ).pack(anchor="w", pady=(5,0))
        self.ai_text = tk.Text(
            txt, height=4, bg=self.BG_INPUT, fg=self.FG_LIGHT,
            insertbackground=self.FG_LIGHT, font=("Helvetica",11),
            wrap="word", borderwidth=0, padx=5, pady=5
        )
        self.ai_text.pack(fill="x", pady=5)
        self.ai_text.config(state="disabled")

        tk.Label(txt, text="Javítás (ebből tanul):",
                 font=("Helvetica",9,"bold"), fg=self.FG_LIGHT, bg=self.BG_DARK
                 ).pack(anchor="w", pady=(10,0))
        self.user_text = tk.Text(
            txt, height=6, bg=self.BG_INPUT, fg=self.FG_LIGHT,
            insertbackground=self.FG_LIGHT, font=("Helvetica",11),
            wrap="word", borderwidth=0, padx=5, pady=5
        )
        self.user_text.pack(fill="both", expand=True, pady=5)

        btn_f = tk.Frame(panel, bg=self.BG_DARK)
        btn_f.pack(fill="x", padx=15, pady=10)

        self.auto_paste_cb = tk.Checkbutton(
            btn_f,
            text="📋 Auto-beillesztés",
            variable=self.auto_paste_var,
            bg=self.BG_DARK, fg=self.FG_LIGHT,
            selectcolor=self.BG_INPUT,
            activebackground=self.BG_DARK, activeforeground=self.FG_ACCENT,
            font=("Helvetica", 9)
        )
        self.auto_paste_cb.pack(side="left", padx=5)

        self.auto_tanulas_cb = tk.Checkbutton(
            btn_f,
            text="🧠 Auto-tanulás",
            variable=self.auto_tanulas_var,
            bg=self.BG_DARK, fg="#00ff66",
            selectcolor=self.BG_INPUT,
            activebackground=self.BG_DARK, activeforeground="#00ff66",
            font=("Helvetica", 9)
        )
        self.auto_tanulas_cb.pack(side="left", padx=5)

        self.auto_queue_label = tk.Label(
            btn_f, text="📦 0/15",
            bg=self.BG_DARK, fg="#888888",
            font=("Helvetica", 9)
        )
        self.auto_queue_label.pack(side="left", padx=2)

        self.train_btn = ttk.Button(
            btn_f, text="💾 Összehasonlítás, Tanulás & Backup",
            command=self.start_learning, state="disabled"
        )
        self.train_btn.pack(side="right", padx=5)

    def _build_factory_tab(self):
        panel = ttk.Frame(self.tab2, style="TNotebook")
        panel.pack(fill="both", expand=True)

        fajl_f = ttk.LabelFrame(panel, text=" Fájlok ")
        fajl_f.pack(fill="x", padx=15, pady=10, ipady=5)

        for row, (lbl, attr, cmd) in enumerate([
            ("1. Hanganyag (.wav):", "wave_path_entry", "browse_wave"),
            ("2. Kézirat (.txt):",   "txt_path_entry",  "browse_txt"),
        ]):
            tk.Label(fajl_f, text=lbl, font=("Helvetica",9,"bold"),
                     bg=self.BG_PANEL, fg=self.FG_LIGHT
                     ).grid(row=row, column=0, sticky="w", padx=10, pady=8)
            entry = ttk.Entry(fajl_f, width=42)
            entry.grid(row=row, column=1, padx=5, pady=8)
            setattr(self, attr, entry)
            ttk.Button(fajl_f, text="Tallózás...",
                       command=getattr(self, cmd)
                       ).grid(row=row, column=2, padx=5, pady=8)

        proc_f = tk.Frame(panel, bg=self.BG_DARK)
        proc_f.pack(fill="both", expand=True, padx=15, pady=5)

        self.factory_log = tk.Text(
            proc_f, height=14, bg="#111111", fg="#00ff66",
            insertbackground="#00ff66", font=("Consolas",10),
            borderwidth=0, padx=5, pady=5
        )
        self.factory_log.pack(fill="both", expand=True, pady=5)
        self.factory_log.tag_configure("warning", foreground="#ffaa00")
        self.factory_log.tag_configure("error",   foreground="#ff4444")
        self.factory_log.tag_configure("success",  foreground="#00ff66")
        self.factory_log.tag_configure("info",     foreground="#00adb5")

        self.factory_progress = ttk.Progressbar(proc_f, mode="determinate")
        self.factory_progress.pack(fill="x", pady=5)

        act_f = tk.Frame(proc_f, bg=self.BG_DARK)
        act_f.pack(fill="x", pady=5)
        self.stop_factory_btn = ttk.Button(
            act_f, text="🛑 Leállítás",
            command=self.request_factory_stop, state="disabled"
        )
        self.stop_factory_btn.pack(side="left")
        self.start_factory_btn = ttk.Button(
            act_f, text="🚀 Kötegelt Tanítás Indítása",
            command=self.start_batch_processing,
            state="disabled", style="Accent.TButton"
        )
        self.start_factory_btn.pack(side="right")

    def _build_overlay(self):
        self.overlay = tk.Toplevel(self.root)
        self.overlay.title("Voicetex HUD")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.overlay.geometry(f"260x55+{sw-290}+{sh-80}")
        self.overlay.attributes("-topmost", True)
        self.overlay.overrideredirect(True)
        self.overlay.attributes("-alpha", 0.92)
        self.overlay.configure(bg="#1a1a1a")

        self.overlay_label = tk.Label(
            self.overlay, text="🎙️ PTT STANDBY",
            font=("Helvetica",10,"bold"), fg="#888888", bg="#1a1a1a"
        )
        self.overlay_label.pack(fill="x", pady=4)
        self.overlay_vu = ttk.Progressbar(
            self.overlay, orient="horizontal", mode="determinate",
            length=240, style="VU.Horizontal.TProgressbar"
        )
        self.overlay_vu.pack(padx=10, fill="x")

        self.overlay.bind("<Button-1>", lambda e: setattr(self, '_drag_xy', (e.x, e.y)))
        self.overlay.bind("<B1-Motion>", self._drag_overlay)
        self.overlay.withdraw()
        self._keep_overlay_top()


    def _build_tooltips(self):
        """Részletes súgó buborékok minden vezérlőhöz."""
        T = ToolTip

        T(self.device_combo,
          "MIKROFON / BEMENETI ESZKÖZ\n\n"
          "Ebből a listából választhatod ki, melyik hangforrást használja az alkalmazás. "
          "Az app automatikusan előnyben részesíti az USB-s, AudioBox vagy '96'-os nevű "
          "eszközt, ha van ilyen csatlakoztatva.\n\n"
          "Ha több mikrofont is használsz, itt válthatsz közöttük. "
          "A változtatás a következő felvételnél lép életbe.")

        T(self.record_btn,
          "PUSH-TO-TALK (PTT) – KÉZZEL VEZÉRELT FELVÉTEL\n\n"
          "Kattints egyszer a felvétel indításához, majd újra a leállításhoz. "
          "Vagy tartsd lenyomva a CTRL+WIN billentyűkombinációt amíg beszélsz, "
          "és engedd el amikor végzel.\n\n"
          "A Whisper AI automatikusan szöveggé alakítja amit mondtál. Ha az "
          "'Automatikus beillesztés' be van kapcsolva, Ctrl+V-vel beilleszti oda "
          "ahol éppen a kurzored áll (pl. Facebook, Word, e-mail).")

        T(self.vad_btn,
          "VAD MÓD – HANGAKTIVITÁS ALAPÚ AUTOMATIKUS FELVÉTEL\n\n"
          "Ha bekapcsolod, az alkalmazás folyamatosan figyeli a mikrofont "
          "a Silero VAD (Voice Activity Detection) neurális hálóval.\n\n"
          "• Amint megszólalsz → automatikusan elindul a felvétel\n"
          "• Amint kb. 0.9 másodpercig csend van → megáll és azonnal átírja\n"
          "• Ezután azonnal újra figyel a következő mondatra\n\n"
          "Ebben a módban nem kell semmilyen gombot nyomni.")

        T(self.time_label,
          "FELVÉTEL IDŐTARTAMA\n\n"
          "PTT módban mutatja az aktuális felvétel hosszát másodpercekben. "
          "Whisper large optimálisan ~30 másodperces szegmenseket kezel. "
          "Hosszabb felvételeknél a felismerés pontossága csökkenhet.")

        T(self.hotkey_label,
          "BILLENTYŰPARANCS (HOTKEY)\n\n"
          "CTRL + WIN lenyomva tartva = felvétel indítása PTT módban\n"
          "Felengedésre = felvétel leállítása és azonnali átírás\n\n"
          "Ez a kombináció akkor is működik, ha az alkalmazás ablaka nincs előtérben – "
          "tehát közvetlenül abba az ablakba diktálhatsz, ahol a kurzored áll.")

        T(self.vu_meter,
          "VU-MÉTER – ÉLŐ MIKROFON SZINTJELZŐ\n\n"
          "Valós időben mutatja a mikrofon bemeneti jelszintjét.\n\n"
          "• Ha felvétel közben mozog → a mikrofon rendesen veszi a hangot\n"
          "• Ha végig nulla marad → valószínűleg rossz hangeszköz van kiválasztva, "
          "a mikrofon némítva van, vagy nem csatlakozik fizikailag")

        T(self.ai_text,
          "WHISPER AI KIMENET – AMIT A GÉP HALLOTT\n\n"
          "Ide kerül a faster-whisper modell által felismert szöveg. "
          "Ez a mező nem szerkeszthető.\n\n"
          "Ha a szöveg helyes → nem kell semmit csinálni, már be is lett illesztve.\n"
          "Ha a szöveg hibás → az alatta lévő javítás mezőben módosítsd, "
          "majd nyomd meg a Tanulás gombot.")

        T(self.user_text,
          "JAVÍTÁS SZÖVEGDOBOZ – EBBŐL TANUL AZ AI\n\n"
          "Ide kerül automatikusan a Whisper kimenete, de szabadon szerkeszthető.\n\n"
          "Ha a gép valamit rosszul értett (pl. személynevet, helynevet, szakkifejezést), "
          "javítsd ki itt a helyes változatra, majd nyomd meg a Tanulás gombot.\n\n"
          "A modell a hang + helyes szöveg párból tanul LoRA finomhangolással.")

        T(self.auto_paste_cb,
          "AUTOMATIKUS BEILLESZTÉS A KURZORNÁL\n\n"
          "Ha be van pipálva:\n"
          "Az átírás után az app a vágólapra másolja a szöveget és Ctrl+V-vel beilleszti "
          "oda ahol éppen a kurzored áll. A vágólap EREDETI tartalma automatikusan "
          "visszaáll beillesztés után (~250 ms késéssel), így nem vész el semmi.\n\n"
          "Ha nincs bepipálva:\n"
          "A szöveg csak az alkalmazás szövegdobozában jelenik meg.")

        T(self.train_btn,
          "TANULÁS ÉS BIZTONSÁGI MENTÉS\n\n"
          "Megnyomva az app összehasonlítja a Whisper eredeti tippjét a te javításoddal, "
          "majd LoRA finomhangolással betanítja a modellt.\n\n"
          "A folyamat lépései:\n"
          "1. LoRA tanítás (5 lépés az adott hangra)\n"
          "2. Zip biztonsági mentés\n"
          "3. LoRA súlyok beolvasztása + CTranslate2 konverzió\n"
          "4. faster-whisper újratöltése az egyedi modellel")

        T(self.wave_path_entry,
          "HOSSZÚ HANGANYAG (.WAV) FÁJL\n\n"
          "Egy hosszabb, tisztán rögzített WAV fájl elérési útja a kötegelt tanításhoz. "
          "Lehet felolvasott szöveg, hangos feljegyzés, előadás részlet.\n\n"
          "Követelmények: WAV formátum, 16kHz+, tiszta felvétel.")

        T(self.txt_path_entry,
          "KÉZIRAT SZÖVEGFÁJL (.TXT)\n\n"
          "A hanganyaghoz tartozó pontos szöveges kézirat.\n\n"
          "Fontos: UTF-8 kódolás, a szöveg tartalmában és sorrendjében pontosan "
          "egyezzen a hanggal. Az app mondatonként párosítja a hangszeleteket.")

        T(self.factory_log,
          "FELDOLGOZÁSI NAPLÓ\n\n"
          "Lépésről lépésre követheted a kötegelt tanítás folyamatát:\n\n"
          "🟡 Sárga = figyelmeztetés (gyenge egyezés, leállítás kérve)\n"
          "🔴 Piros = hiba\n"
          "🟢 Zöld = sikeres lépés\n"
          "🔵 Kék = folyamatban lévő művelet")

        T(self.factory_progress,
          "HALADÁSI SÁV\n\n"
          "Megmutatja hány mondatot dolgozott fel az app az összes feldolgozandóból.")

        T(self.stop_factory_btn,
          "KÖTEGELT TANÍTÁS LEÁLLÍTÁSA\n\n"
          "Biztonságos leállítás – az app befejezi az éppen futó tanítási lépést, "
          "elmenti az eddig elkészült modellt, zip mentést készít, majd megáll.\n\n"
          "Semmi nem vész el az eddig feldolgozottakból.")

        T(self.start_factory_btn,
          "AUTOMATA KÖTEGELT TANÍTÁS INDÍTÁSA\n\n"
          "Egy hosszú hangfájlt és kéziratot dolgoz fel automatikusan.\n\n"
          "A folyamat: mondatonkénti darabolás → Whisper átírás → egyezés mérése → "
          "ha ≥40%: LoRA tanítás. Ha <40%: kihagyás (szinkronhiba ellen).")

    def _drag_overlay(self, event):
        dx, dy = getattr(self, '_drag_xy', (0,0))
        self.overlay.geometry(f"+{self.overlay.winfo_x()-dx+event.x}+{self.overlay.winfo_y()-dy+event.y}")

    def _keep_overlay_top(self):
        try:
            if self.overlay.winfo_exists():
                self.overlay.lift()
                self.overlay.attributes("-topmost", True)
        except Exception:
            pass
        self.root.after(500, self._keep_overlay_top)

    # ── Tallózók ─────────────────────────────────────────────────────────────

    def browse_wave(self):
        f = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")])
        if f:
            self.wave_path_entry.delete(0, tk.END)
            self.wave_path_entry.insert(0, f)

    def browse_txt(self):
        f = filedialog.askopenfilename(filetypes=[("Szöveg", "*.txt")])
        if f:
            self.txt_path_entry.delete(0, tk.END)
            self.txt_path_entry.insert(0, f)

    # ── Log / státusz ─────────────────────────────────────────────────────────

    def log_to_factory(self, text, color=None):
        self.root.after(0, lambda: self._safe_log(text, color))

    def _safe_log(self, text, color):
        tag = color if color in ("warning","error","success","info") else None
        if tag:
            self.factory_log.insert(tk.END, text+"\n", tag)
        else:
            self.factory_log.insert(tk.END, text+"\n")
        self.factory_log.see(tk.END)

    def log_status(self, text):
        self.root.after(0, lambda: self.status_bar.config(text=text))

    # ── Modell inicializálás ──────────────────────────────────────────────────

    def init_model(self):
        """Háttérszálon: faster-whisper + opcionálisan Silero VAD betöltése."""
        try:
            self.device      = "cuda" if torch.cuda.is_available() else "cpu"
            self.compute_type = "float16" if torch.cuda.is_available() else "int8"
            self.log_status("⚙️ faster-whisper modell betöltése...")
            self.load_active_model()

            if SILERO_VAD_ELERHETO:
                self.log_status("🎙️ Silero VAD betöltése...")
                self.vad_model = load_silero_vad()
            else:
                self.vad_model = None

            self.root.after(0, self.enable_ui_after_load)
        except Exception as e:
            self.root.after(0, lambda m=str(e): self._show_error(m))

    def load_active_model(self):
        """faster-whisper modell betöltése – most csak large-v2 alap modell."""
        if not FASTER_WHISPER_ELERHETO:
            raise RuntimeError(
                "A faster-whisper nincs telepítve!\n"
                "Telepítsd: pip install faster-whisper"
            )
        ct2_ok = os.path.exists(os.path.join(CT2_MODEL_DIR, "model.bin"))
        print(f"[MODELL] CT2 mappa létezik: {ct2_ok}  →  {CT2_MODEL_DIR}", flush=True)
        # CT2-t most nem töltjük be – n_mels ütközési hiba miatt
        # Ha a CT2 mappa létezik de hibás, figyelmen kívül hagyjuk
        print(f"[MODELL] {FW_MODEL_NAME} töltése HuggingFace-ről...", flush=True)
        self.log_status(f"🌱 faster-whisper {FW_MODEL_NAME} töltése...")
        self.fw_model = WhisperModel(
            FW_MODEL_NAME, device=self.device,
            compute_type=self.compute_type
        )
        n = getattr(getattr(self.fw_model, "feature_extractor", None), "n_mels", "?")
        print(f"[MODELL] Betöltve – n_mels={n}", flush=True)
        self.log_status(f"✅ Modell kész – n_mels={n}")

    def enable_ui_after_load(self):
        self.record_btn.config(state="normal")
        self.start_factory_btn.config(state="normal")
        if self.vad_model is not None:
            self.vad_btn.config(state="normal")
        else:
            self.vad_btn.config(
                state="disabled",
                text="🤖 VAD (silero-vad nincs telepítve)"
            )
        self._refresh_vu()
        self._populate_devices()
        self.overlay.deiconify()
        self.overlay.lift()
        if KEYBOARD_ELERHETO:
            try:
                keyboard.on_press_key("win",   self._hotkey_down)
                keyboard.on_release_key("win", self._hotkey_up)
            except Exception as e:
                print(f"Hotkey hiba: {e}")
        self.log_status("🚀 Voicetex v2 kész – faster-whisper aktív!")

    def _show_error(self, msg):
        self.status_bar.config(text="❌ Indítási hiba!")
        messagebox.showerror("Hiba", f"Nem sikerült elindítani a modellt.\n\n{msg}")

    # ── Eszköz lista ──────────────────────────────────────────────────────────

    def _populate_devices(self):
        if not MIKROFON_ELERHETO:
            self.device_combo.config(values=["Nincs hangeszköz!"])
            self.device_combo.current(0)
            return
        try:
            eszkozok = sd.query_devices()
            nevek, self.minden_eszkoz_lista = [], []
            pref, pref_score, cnt = 0, 0, 0
            for i, d in enumerate(eszkozok):
                if d['max_input_channels'] > 0:
                    nevek.append(f"{i}: {d['name']} ({int(d['max_input_channels'])} ch)")
                    self.minden_eszkoz_lista.append(i)
                    n = d['name'].lower()
                    # Prioritás: AudioBox/96 > USB mikrofon > egyéb
                    if "audiobox" in n or "96" in n:
                        score = 3
                    elif "usb" in n and "mikrofon" in n:
                        score = 2
                    elif "usb" in n:
                        score = 1
                    else:
                        score = 0
                    if score > pref_score:
                        pref_score = score
                        pref = cnt
                    cnt += 1
            if nevek:
                self.device_combo.config(values=nevek)
                self.device_combo.current(pref)
        except Exception as e:
            self.log_status(f"⚠️ Eszköz hiba: {e}")

    # ── VAD mód ───────────────────────────────────────────────────────────────

    def toggle_vad(self):
        if self.vad_aktiv:
            self._stop_vad()
        else:
            self._start_vad()

    def _start_vad(self):
        if self.vad_model is None:
            messagebox.showwarning("VAD", "A silero-vad nincs betöltve!")
            return
        self.vad_aktiv  = True
        self.vad_beszel = False
        self.record_btn.config(state="disabled")
        self.vad_btn.config(text="🤖 VAD mód: BE  (katt a leállításhoz)", style="VADActive.TButton")
        self.log_status("🎙️ VAD mód aktív – automatikusan figyeli a hangot...")
        self.overlay_label.config(text="🤖 VAD FIGYELÉS", fg="#00ff66", bg="#1a1a1a")
        self.overlay.deiconify()
        threading.Thread(target=self._vad_thread, daemon=True).start()

    def _stop_vad(self):
        self.vad_aktiv  = False
        self.vad_beszel = False
        self.record_btn.config(state="normal")
        self.vad_btn.config(text="🤖 VAD mód: KI", style="VAD.TButton")
        self.log_status("🎙️ VAD mód leállítva.")
        self._overlay_standby()

    def _vad_thread(self):
        """
        Folyamatos VAD figyelés háttérszálon.
        512 mintás (32ms) chunkokat olvas, Silero VAD dönt a hangkezdetről/végéről.
        """
        try:
            vad_iter = VADIterator(
                self.vad_model,
                threshold=VAD_KUSZOB,
                sampling_rate=MINTAVETELI_FREKVENCIA,
                min_silence_duration_ms=VAD_CSEND_MS,
                speech_pad_ms=VAD_PADDING_MS
            )

            idx = self.device_combo.current()
            dev = self.minden_eszkoz_lista[idx] if 0 <= idx < len(self.minden_eszkoz_lista) else None

            audio_buf = []
            CHUNK = 512  # silero: pontosan 512 minta kell 16kHz-en

            with sd.InputStream(
                samplerate=MINTAVETELI_FREKVENCIA,
                channels=1, dtype='float32',
                device=dev, blocksize=CHUNK
            ) as stream:
                while self.vad_aktiv:
                    chunk, _ = stream.read(CHUNK)
                    flat = chunk.flatten()

                    # VU frissítés
                    self.aktualis_vu_szint = float(np.sqrt(np.mean(flat**2)))

                    speech_dict = vad_iter(torch.from_numpy(flat), return_seconds=False)

                    if speech_dict:
                        if 'start' in speech_dict and not self.vad_beszel:
                            self.vad_beszel = True
                            audio_buf = [flat.copy()]
                            self.root.after(0, self._vad_ui_recording)

                        elif 'end' in speech_dict and self.vad_beszel:
                            audio_buf.append(flat.copy())
                            self.vad_beszel = False
                            self.root.after(0, self._vad_ui_processing)
                            # Felvett audio feldolgozása
                            self._vad_save_and_transcribe(audio_buf.copy())
                            audio_buf = []

                    elif self.vad_beszel:
                        audio_buf.append(flat.copy())

        except Exception as e:
            self.root.after(0, lambda m=str(e): self.log_status(f"❌ VAD hiba: {m}"))
        finally:
            self.vad_aktiv  = False
            self.vad_beszel = False
            self.root.after(0, self._vad_ui_standby_restore)

    def _vad_ui_recording(self):
        self.overlay.configure(bg="#440000")
        self.overlay_label.config(text="🔴 VAD – RÖGZÍT...", fg="#ffffff", bg="#440000")

    def _vad_ui_processing(self):
        self.overlay.configure(bg="#333300")
        self.overlay_label.config(text="⏳ VAD – FELDOLGOZ...", fg="#ffff00", bg="#333300")
        self.aktualis_vu_szint = 0.0

    def _vad_ui_standby_restore(self):
        self.record_btn.config(state="normal")
        self.vad_btn.config(text="🤖 VAD mód: KI", style="VAD.TButton")
        self._overlay_standby()

    def _vad_save_and_transcribe(self, buf):
        """VAD által összegyűjtött audio mentése és átírás."""
        try:
            os.makedirs(DATASET_DIR, exist_ok=True)
            fajlnev = os.path.join(DATASET_DIR, f"vad_{int(time.time())}.wav")
            audio = np.concatenate(buf, axis=0)
            wav.write(fajlnev, MINTAVETELI_FREKVENCIA, (audio * 32767).astype(np.int16))
            self.utolso_hang_utvonal = fajlnev
            self.run_inference()
        except Exception as e:
            self.root.after(0, lambda m=str(e): self.log_status(f"❌ VAD mentési hiba: {m}"))

    # ── PTT felvétel ──────────────────────────────────────────────────────────

    def toggle_recording(self):
        if not self.is_recording:
            self.start_recording_process()
        else:
            self.stop_recording_process()

    def start_recording_process(self):
        if self.is_recording or self.vad_aktiv: return
        self.is_recording = True
        self.record_btn.config(text="🛑 Engedd el")
        self.device_combo.config(state="disabled")
        self.overlay.configure(bg="#440000")
        self.overlay_label.config(text="🔴 PTT – RÖGZÍT...", fg="#ffffff", bg="#440000")
        self.overlay.deiconify()
        self.overlay.lift()
        self.hang_adatok       = []
        self.record_start_time = time.time()
        self._update_timer()
        threading.Thread(target=self._record_thread, daemon=True).start()

    def stop_recording_process(self):
        if not self.is_recording: return
        self.is_recording = False
        self.record_btn.config(state="disabled", text="⏳ Whisper AI...")
        self.overlay.configure(bg="#333300")
        self.overlay_label.config(text="⏳ FELDOLGOZÁS...", fg="#ffff00", bg="#333300")

    def _record_thread(self):
        fajlnev = os.path.join(DATASET_DIR, f"ptt_{int(time.time())}.wav")
        os.makedirs(DATASET_DIR, exist_ok=True)
        self.utolso_hang_utvonal = fajlnev
        try:
            idx = self.device_combo.current()
            if 0 <= idx < len(self.minden_eszkoz_lista):
                dev      = self.minden_eszkoz_lista[idx]
                max_ch   = int(sd.query_devices(dev)['max_input_channels'])
            else:
                dev, max_ch = None, 1

            def cb(indata, frames, t, status):
                if self.is_recording:
                    self.hang_sor.put(indata.copy())
                    self.aktualis_vu_szint = float(np.sqrt(np.mean(indata**2)))

            if MIKROFON_ELERHETO:
                # Ha a kiválasztott eszköz érvénytelen, fallback az alapértelmezettre
                for try_dev, try_ch in ([(dev, max_ch)] if dev is not None else []) + [(None, 1)]:
                    try:
                        with sd.InputStream(samplerate=MINTAVETELI_FREKVENCIA,
                                            channels=try_ch, device=try_dev, callback=cb):
                            print(f"[MIK] Felvétel – eszköz: {try_dev}", flush=True)
                            self.root.after(0, lambda d=try_dev: self.log_status(
                                f"🎙️ Eszköz: {'#'+str(d) if d is not None else 'alapértelmezett'}"))
                            while self.is_recording or not self.hang_sor.empty():
                                try:
                                    self.hang_adatok.append(self.hang_sor.get(timeout=0.05))
                                except queue.Empty:
                                    pass
                        break  # sikeres
                    except Exception as dev_err:
                        print(f"[MIK] Eszköz {try_dev} nem elérhető: {dev_err}", flush=True)
                        if try_dev is None:
                            raise RuntimeError(f"Egyik mikrofon sem elérhető: {dev_err}")
            else:
                while self.is_recording:
                    time.sleep(0.1)
                self.hang_adatok.append(np.zeros((MINTAVETELI_FREKVENCIA*3,1), dtype=np.float32))

            if self.hang_adatok:
                total = np.concatenate(self.hang_adatok, axis=0)
                if total.ndim > 1 and total.shape[1] > 1:
                    mono = total[:, np.argmax(
                        [np.max(np.abs(total[:,c])) for c in range(total.shape[1])]
                    )]
                else:
                    mono = total.flatten()
                wav.write(fajlnev, MINTAVETELI_FREKVENCIA, (mono*32767).astype(np.int16))
                self.run_inference()
            else:
                self.root.after(0, self._reset_ptt_btn)
        except Exception as rec_err:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda m=str(rec_err): self.log_status(f"❌ Felvételi hiba: {m}"))
            self.root.after(0, self._reset_ptt_btn)

    # ── Whisper inferencia (faster-whisper) ───────────────────────────────────

    def run_inference(self):
        """Hangfájl átírása faster-whisper-rel, majd megjelenítés."""
        try:
            print(f"[INFO] Átírás indul: {self.utolso_hang_utvonal}", flush=True)
            sr, audio_np = wav.read(self.utolso_hang_utvonal)
            audio_np = audio_np.astype(np.float32) / 32767.0
            rms = float(np.sqrt(np.mean(audio_np**2)))
            print(f"[INFO] RMS={rms:.5f}", flush=True)

            if rms < 0.0015:
                print("[INFO] Túl halk – süket csend", flush=True)
                self.root.after(0, lambda: self.display_result("[Süket csend – hangosabban?]"))
                return

            segments_gen, _ = self.fw_model.transcribe(
                self.utolso_hang_utvonal,
                language="hu",
                beam_size=3,
                vad_filter=False
            )
            # Listává alakítjuk, hogy bizalmat is mérjünk
            segments_list = list(segments_gen)
            text_result = " ".join(s.text.strip() for s in segments_list).strip()
            print(f"[INFO] Whisper eredmény: '{text_result}'", flush=True)

            # Bizalom számítás (avg_logprob: 0=tökéletes, -1=bizonytalan)
            if segments_list:
                avg_conf = sum(s.avg_logprob for s in segments_list) / len(segments_list)
            else:
                avg_conf = -1.0
            print(f"[INFO] Bizalom: {avg_conf:.3f}  (küszöb: {AUTO_TANULAS_KUSZOB})", flush=True)

            # Hallucináció szűrő
            if any(b in text_result.lower() for b in ["amara","felirat","subtitle","közösség"]):
                text_result = ""

            # Auto-tanulás: ha elég biztos volt és engedélyezett
            if (text_result.strip()
                    and avg_conf >= AUTO_TANULAS_KUSZOB
                    and self.auto_tanulas_var.get()):
                self._auto_queue_mentes(self.utolso_hang_utvonal, text_result, avg_conf)

            def _paste(szoveg=text_result):
                if self.auto_paste_var.get() and KEYBOARD_ELERHETO and szoveg.strip():
                    # Vágólap eredeti tartalmának mentése
                    try:
                        regi = self.root.clipboard_get()
                    except Exception:
                        regi = None
                    # Beillesztés
                    self.root.clipboard_clear()
                    self.root.clipboard_append(szoveg)
                    # Ctrl+V háttérszálon – ne blokkolja a UI-t
                    def _do(r=regi):
                        time.sleep(0.15)
                        keyboard.send("ctrl+v")
                        time.sleep(0.25)
                        def _restore(rv=r):
                            try:
                                self.root.clipboard_clear()
                                if rv is not None:
                                    self.root.clipboard_append(rv)
                            except Exception:
                                pass
                        self.root.after(0, _restore)
                    threading.Thread(target=_do, daemon=True).start()
                self.display_result(szoveg if szoveg.strip() else "[Nem értett semmit]")

            self.root.after(0, _paste)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda m=str(e): self._inference_error(m))

    def display_result(self, text):
        self.ai_text.config(state="normal")
        self.ai_text.delete("1.0", tk.END)
        self.ai_text.insert("1.0", text)
        self.ai_text.config(state="disabled")
        self.user_text.delete("1.0", tk.END)
        self.user_text.insert("1.0", text)
        self._reset_ptt_btn()
        self.train_btn.config(state="normal")
        self.log_status("📋 Szöveg beillesztve és vágólapra másolva!")

    def _inference_error(self, msg):
        print(f"[HIBA] _inference_error: {msg}", flush=True)
        self.log_status(f"❌ Hiba: {msg[:80]}")
        messagebox.showerror("Átírási hiba", f"A Whisper nem tudott átírni:\n\n{msg[:300]}")
        self._reset_ptt_btn()

    def _reset_ptt_btn(self):
        self.is_recording      = False
        self.aktualis_vu_szint = 0.0
        self.record_btn.config(state="normal", text="🎤 PTT – Tartsd nyomva")
        self.device_combo.config(state="readonly")
        self._overlay_standby()

    def _overlay_standby(self):
        self.overlay.configure(bg="#1a1a1a")
        txt = "🤖 VAD FIGYELÉS" if self.vad_aktiv else "🎙️ PTT STANDBY"
        clr = "#00ff66"       if self.vad_aktiv else "#888888"
        self.overlay_label.config(text=txt, fg=clr, bg="#1a1a1a")

    # ── Timer / VU ────────────────────────────────────────────────────────────

    def _update_timer(self):
        if self.is_recording:
            self.time_label.config(text=f"⏱ {time.time()-self.record_start_time:.1f} mp")
            self.root.after(100, self._update_timer)

    def _refresh_vu(self):
        val = min(int(self.aktualis_vu_szint * 350), 100)
        self.vu_meter.config(value=val)
        self.overlay_vu.config(value=val)
        self.root.after(30, self._refresh_vu)

    # ── Hotkey ────────────────────────────────────────────────────────────────

    def _hotkey_down(self, event):
        if keyboard.is_pressed("ctrl") and not self.is_recording and not self.vad_aktiv:
            self.root.after(0, self.start_recording_process)

    def _hotkey_up(self, event):
        if self.is_recording:
            self.root.after(0, self.stop_recording_process)

    # ── Tanítás ───────────────────────────────────────────────────────────────

    def start_learning(self):
        javitott = self.user_text.get("1.0", tk.END).strip()
        if not javitott:
            messagebox.showwarning("Figyelem", "Üres szövegből nem tudok tanulni!")
            return
        if not self.utolso_hang_utvonal or not os.path.exists(self.utolso_hang_utvonal):
            messagebox.showwarning("Nincs hangfájl",
                "Még nem rögzítettél hangot!\nElőbb vegyél fel valamit.")
            return
        self.train_btn.config(state="disabled")
        self.record_btn.config(state="disabled")
        self.log_status("🧠 LoRA finomhangolás indul...")
        threading.Thread(target=self._train_wrapper, args=(javitott,), daemon=True).start()

    def _train_wrapper(self, javitott):
        try:
            # 1. Tanítás
            del self.fw_model
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            hatter_tanitas_process(self.utolso_hang_utvonal, javitott, self.device)

            # 2. Zip backup
            self.log_status("💾 LoRA zip backup...")
            lora_automatikus_mentes()

            # 3. LoRA → CT2 konverzió
            self.log_status("⚙️ faster-whisper konverzió folyamatban...")
            lora_merge_es_ct2_konvertalas(self.log_status)

            # 4. faster-whisper újratöltés
            self.load_active_model()
            self.log_status("✅ Tanulás és konverzió kész – egyedi modell aktív!")
            gep_beszel_magyarul("Megtanultam és aktiváltam az egyedi faster-whisper modellt.")
            self.root.after(0, lambda: messagebox.showinfo(
                "Siker", "Tanulás kész!\nAz egyedi modell mostantól aktív."))
        except Exception as e:
            self.log_status(f"❌ Tanítási hiba: {e}")
            self.load_active_model()
        self.root.after(0, lambda: self.record_btn.config(state="normal"))

    # ── Kötegelt tanítás ──────────────────────────────────────────────────────

    def request_factory_stop(self):
        self.stop_factory_requested = True
        self.log_to_factory("🛑 Leállítás kérve...", "warning")
        self.stop_factory_btn.config(state="disabled")

    def start_batch_processing(self):
        if not DARABOLO_ELERHETO:
            messagebox.showerror("Hiányzó csomag",
                "Kötegelt feldolgozáshoz szükséges:\n  pip install librosa soundfile")
            return
        wave = self.wave_path_entry.get().strip()
        txt  = self.txt_path_entry.get().strip()
        if not wave or not txt:
            messagebox.showwarning("Figyelem", "Add meg mindkét fájlt!")
            return
        self.start_factory_btn.config(state="disabled")
        self.stop_factory_btn.config(state="normal")
        self.record_btn.config(state="disabled")
        self.factory_log.delete("1.0", tk.END)
        self.stop_factory_requested = False
        threading.Thread(target=self._batch_thread, args=(wave, txt), daemon=True).start()

    def _batch_thread(self, wave_path, txt_path):
        try:
            self.log_to_factory("📖 Kézirat beolvasása...")
            with open(txt_path, encoding="utf-8") as f:
                szoveg = f.read().replace("\n"," ").strip()
            mondatok = [m.strip() for m in re.split(r'(?<=[.?!])\s+', szoveg) if m.strip()]
            self.log_to_factory(f"✨ Mondatok: {len(mondatok)}")

            self.log_to_factory("🎵 Hanganyag szeletelése...")
            y, _ = librosa.load(wave_path, sr=MINTAVETELI_FREKVENCIA)
            intervals = librosa.effects.split(y, top_db=26, frame_length=2048, hop_length=512)
            self.log_to_factory(f"✂️ Szeletek: {len(intervals)}")

            n = min(len(mondatok), len(intervals))
            self.root.after(0, lambda: self.factory_progress.config(max=n, value=0))

            temp = "./temp_szeletek"
            os.makedirs(temp, exist_ok=True)

            for i in range(n):
                if self.stop_factory_requested:
                    self.log_to_factory("🛑 Leállítva.", "warning"); break

                mondat = mondatok[i]
                self.log_to_factory(f"\n[{i+1}/{n}] {mondat[:60]}...")

                s, e = intervals[i]
                szelet = y[s:e]

                if np.sqrt(np.mean(szelet**2)) < 0.005:
                    self.log_to_factory("🤫 Túl halk, kihagyva.", "warning")
                    self.root.after(0, lambda v=i+1: self.factory_progress.config(value=v))
                    continue

                szelet_ut = os.path.join(temp, f"sz_{i}.wav")
                sf.write(szelet_ut, szelet, MINTAVETELI_FREKVENCIA)

                # faster-whisper inferencia a szelethez
                segs, _ = self.fw_model.transcribe(szelet_ut, language="hu",
                                                   beam_size=3, vad_filter=True)
                tipp = " ".join(s.text.strip() for s in segs).strip()
                if any(b in tipp.lower() for b in ["amara","felirat","subtitle","közösség"]):
                    tipp = ""

                hasonlo = hasonlosag_arány(tipp, mondat)
                self.log_to_factory(f"🔍 Tipp: '{tipp}'")
                self.log_to_factory(f"📊 Egyezés: {hasonlo*100:.1f}%")

                if hasonlo < 0.40:
                    self.log_to_factory("⚠️ Gyenge egyezés, kihagyva.", "warning")
                    if os.path.exists(szelet_ut): os.remove(szelet_ut)
                    self.root.after(0, lambda v=i+1: self.factory_progress.config(value=v))
                    continue

                self.log_to_factory("🧠 Tanítás...", "info")
                del self.fw_model
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                hatter_tanitas_process(szelet_ut, mondat, self.device)
                lora_automatikus_mentes()
                lora_merge_es_ct2_konvertalas(self.log_to_factory)
                self.load_active_model()

                if os.path.exists(szelet_ut): os.remove(szelet_ut)
                self.root.after(0, lambda v=i+1: self.factory_progress.config(value=v))
                self.log_to_factory("✅ Kész!", "success")

            if os.path.exists(temp) and not os.listdir(temp):
                os.rmdir(temp)

            self.log_to_factory("\n🏁 FOLYAMAT KÉSZ!", "success")
            gep_beszel_magyarul("A kötegelt tanítás sikeresen befejeződött.")
            self.root.after(0, lambda: messagebox.showinfo("Kész","Kötegelt tanítás lefutott!"))

        except Exception as e:
            self.log_to_factory(f"❌ Hiba: {e}", "error")
            self.load_active_model()
        finally:
            self.root.after(0, lambda: self.start_factory_btn.config(state="normal"))
            self.root.after(0, lambda: self.stop_factory_btn.config(state="disabled"))
            self.root.after(0, lambda: self.record_btn.config(state="normal"))


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    VoicetexApp(root)
    root.mainloop()