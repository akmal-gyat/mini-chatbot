# Mini Indonesian Chatbot

Proyek belajar membangun **small Decoder-only Transformer (mini-GPT)** dari nol menggunakan **Python** dan **PyTorch** di **Google Colab (GPU Tesla T4)**.

## Fitur & Implementasi
- **Arsitektur Transformer**: Token & positional embedding, Multi-Head Causal Self-Attention, LayerNorm, Feed-Forward (GELU), dan residual connection.
- **Character-Level Tokenizer**: Memetakan karakter unik ke indeks integer (huruf kecil agar kosakata lebih ringkas).
- **Multi-File Dataset Loader**: Membaca dan mengacak otomatis semua file `.txt` di folder `datasets/` (format `user:` / `bot:`).
- **Anti-Overfitting**:
  - `dropout = 0.2` & `weight_decay = 0.05` pada optimizer `AdamW`.
  - Menyimpan bobot terbaik (`checkpoint_best.pt`) hanya saat `val loss` mencapai rekor terendah.
  - **Early Stopping** otomatis jika `val loss` berhenti membaik.
- **Top-K Sampling & Temperature**: Mengurangi lompatan kata acak saat generate balasan (`temperature=0.45`, `top_k=15`).

## Struktur Folder (Google Drive)
```text
mini_gpt_chatbot/
├── datasets/
│   ├── training_data.txt
│   └── Training Data Extra.txt
└── checkpoint_best.pt   # dibuat otomatis saat training (tidak di-push ke GitHub)
