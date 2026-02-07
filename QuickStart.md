# 🚀 Fake News Detector - Quick Startup Guide

## Prerequisites
- MongoDB installed at `D:\MongoDB\`
- All dependencies installed (`pip install -r requirements.txt`, `npm install`)

---

## Start Services (4 CMD Windows)

### 1️⃣ Terminal 1: MongoDB
```bash
D:\MongoDB\mongodb-win32-x86_64-windows-8.2.3\bin\mongod --dbpath D:\MongoDB\data
```
**Status:** Keep running

---

### 2️⃣ Terminal 2: Flask Backend
```bash
cd E:\fakelove\fake_news_project\backend
python app.py
```
**Check:** Should show "✓ LSTM model loaded" and "✓ BERT model loaded"  
**Port:** 5000

---

### 3️⃣ Terminal 3: FastAPI Service
```bash
cd E:\fakelove\fake_news_project\backend\fastapi_service
python main.py
```
**Port:** 8000  
**Docs:** http://127.0.0.1:8000/docs

---

### 4️⃣ Terminal 4: React Frontend
```bash
cd E:\fakelove\fake_news_project\frontend
npm start
```
**Port:** 3000  
**Opens:** http://localhost:3000

---

## 🔗 Access URLs

| Service | URL | Purpose |
|---------|-----|---------|
| Frontend | http://localhost:3000 | Main UI |
| Flask API | http://127.0.0.1:5000/health | Backend health |
| FastAPI Docs | http://127.0.0.1:8000/docs | API documentation |
| Analytics | http://localhost:3000/analytics | Stats dashboard |

---

## ⚡ Quick Test
1. Open http://localhost:3000
2. Paste news text in Text Detection
3. Click "Analyze with Dual AI"
4. Should see LSTM + BERT predictions

---

## 🛑 Shutdown
- Press `Ctrl+C` in each terminal (order doesn't matter)
- Close all 4 terminal windows

---

## 🐛 Troubleshooting

**Port already in use:**
```bash
# Windows: Kill process on port
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

**MongoDB won't start:**
- Check if MongoDB is already running
- Verify data folder exists: `D:\MongoDB\data`

**React won't compile:**
```bash
cd E:\fnfl\frontend
npm install
npm start
```

**Models not loading:**
- Verify files in `backend/model/` folder
- Re-run training scripts if needed

---

## 📌 Notes
- MongoDB must start first
- Keep all 4 terminals open while using the app
- Frontend auto-reloads on code changes
- Backend requires manual restart after changes

---

**Save this file as `QUICK_START.md` in your project root!**