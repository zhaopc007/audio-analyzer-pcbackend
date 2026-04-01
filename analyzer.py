from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import librosa
import pyloudnorm as pyln
import numpy as np
import tempfile
from typing import Dict, Any

app = FastAPI(title="Audio Quality Analyzer API")

# CORS 配置 - 允许所有域名（生产环境建议指定具体域名）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境建议改为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def calculate_loudness(audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """计算响度 (LUFS)"""
    meter = pyln.Meter(sample_rate)
    loudness = meter.integrated_loudness(audio_data)
    
    if -14 <= loudness <= -12:
        status = "excellent"
        score = 95
        details = "完美符合直播标准"
    elif -16 <= loudness < -14:
        status = "good"
        score = 85
        details = "接近直播标准，略低"
    elif -12 < loudness <= -10:
        status = "good"
        score = 80
        details = "接近直播标准，略高"
    elif loudness < -20:
        status = "poor"
        score = 40
        details = "响度过低，需要提升增益"
    elif loudness > -6:
        status = "poor"
        score = 35
        details = "响度过高，可能失真"
    else:
        status = "warning"
        score = 60
        details = "需要调整以达到最佳标准"
    
    return {
        "score": score,
        "value": f"{loudness:.1f} LUFS",
        "status": status,
        "details": details,
        "numeric_value": float(loudness)
    }


def calculate_spectrum(audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """计算频谱分布"""
    spectral_centroids = librosa.feature.spectral_centroid(
        y=audio_data, sr=sample_rate
    )[0]
    mean_centroid = np.mean(spectral_centroids)
    
    stft = np.abs(librosa.stft(audio_data))
    freqs = librosa.fft_frequencies(sr=sample_rate)
    
    low_mask = (freqs >= 20) & (freqs < 250)
    mid_mask = (freqs >= 250) & (freqs < 4000)
    high_mask = (freqs >= 4000) & (freqs < 20000)
    
    low_energy = np.sum(stft[low_mask, :])
    mid_energy = np.sum(stft[mid_mask, :])
    high_energy = np.sum(stft[high_mask, :])
    total_energy = low_energy + mid_energy + high_energy
    
    low_ratio = (low_energy / total_energy) * 100 if total_energy > 0 else 0
    high_ratio = (high_energy / total_energy) * 100 if total_energy > 0 else 0
    
    if 15 <= low_ratio <= 35 and 15 <= high_ratio <= 35:
        status = "excellent"
        score = 92
        value = "优秀平衡"
        details = "高低频分布非常均衡"
    elif 10 <= low_ratio <= 40 and 10 <= high_ratio <= 40:
        status = "good"
        score = 78
        value = "良好平衡"
        details = "高低频分布合理"
    elif low_ratio > 50:
        status = "warning"
        score = 55
        value = "低频过多"
        details = "低频过重，建议削减 100-300Hz"
    elif high_ratio > 50:
        status = "warning"
        score = 55
        value = "高频过多"
        details = "高频过重，建议衰减 8kHz 以上"
    else:
        status = "warning"
        score = 60
        value = "需要调整"
        details = "频谱分布不够均衡"
    
    return {
        "score": score,
        "value": value,
        "status": status,
        "details": details,
        "low_ratio": float(low_ratio),
        "high_ratio": float(high_ratio),
        "centroid": float(mean_centroid)
    }


def calculate_dynamic_range(audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """计算动态范围"""
    rms = np.sqrt(np.mean(audio_data ** 2))
    peak = np.max(np.abs(audio_data))
    
    if rms > 0:
        crest_factor = 20 * np.log10(peak / rms)
    else:
        crest_factor = 0
    
    if 12 <= crest_factor <= 20:
        status = "excellent"
        score = 90
        value = f"{crest_factor:.1f} dB"
        details = "动态范围优秀，保留良好细节"
    elif 8 <= crest_factor < 12:
        status = "good"
        score = 75
        value = f"{crest_factor:.1f} dB"
        details = "动态范围适中"
    elif 20 < crest_factor <= 25:
        status = "good"
        score = 70
        value = f"{crest_factor:.1f} dB"
        details = "动态范围较大，可适度压缩"
    elif crest_factor < 8:
        status = "warning"
        score = 45
        value = f"{crest_factor:.1f} dB"
        details = "压缩过度，动态不足"
    else:
        status = "warning"
        score = 50
        value = f"{crest_factor:.1f} dB"
        details = "动态范围过大，建议适度压缩"
    
    return {
        "score": score,
        "value": value,
        "status": status,
        "details": details,
        "crest_factor": float(crest_factor)
    }


def calculate_noise_floor(audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """计算底噪"""
    frame_size = int(sample_rate * 0.1)
    hop_size = frame_size // 2
    
    if len(audio_data) < frame_size:
        return {
            "score": 50,
            "value": "N/A",
            "status": "warning",
            "details": "音频太短，无法分析底噪"
        }
    
    frames = librosa.util.frame(audio_data, frame_length=frame_size, hop_length=hop_size)
    frame_energies = np.array([np.sum(frame ** 2) for frame in frames.T])
    
    noise_threshold = np.percentile(frame_energies, 10)
    noise_db = 10 * np.log10(noise_threshold + 1e-10)
    
    if noise_db < -70:
        status = "excellent"
        score = 95
        value = f"{noise_db:.1f} dB"
        details = "底噪控制优秀，非常干净"
    elif -70 <= noise_db < -60:
        status = "good"
        score = 85
        value = f"{noise_db:.1f} dB"
        details = "底噪控制良好"
    elif -60 <= noise_db < -50:
        status = "warning"
        score = 65
        value = f"{noise_db:.1f} dB"
        details = "底噪可闻，建议使用降噪"
    else:
        status = "poor"
        score = 40
        value = f"{noise_db:.1f} dB"
        details = "底噪严重，需要降噪处理"
    
    return {
        "score": score,
        "value": value,
        "status": status,
        "details": details,
        "noise_db": float(noise_db)
    }


def generate_suggestions(metrics: Dict[str, Dict]) -> list:
    """生成调音建议"""
    suggestions = []
    
    loudness = metrics["loudness"]
    if loudness["status"] == "poor":
        if loudness.get("numeric_value", 0) < -20:
            suggestions.append({
                "type": "warning",
                "title": "响度优化",
                "content": f"当前响度为{loudness['value']}，远低于直播标准。建议使用增益插件提升整体音量。"
            })
        else:
            suggestions.append({
                "type": "warning",
                "title": "响度优化",
                "content": f"当前响度为{loudness['value']}，高于直播标准。建议降低增益以避免失真。"
            })
    elif loudness["status"] == "warning":
        suggestions.append({
            "type": "tip",
            "title": "响度优化",
            "content": f"当前响度为{loudness['value']}。建议微调增益以达到 -14 到 -12 LUFS 的直播标准。"
        })
    else:
        suggestions.append({
            "type": "success",
            "title": "响度表现",
            "content": f"响度为{loudness['value']}，{loudness['details']}。继续保持！"
        })
    
    spectrum = metrics["spectrum"]
    if spectrum["status"] == "warning":
        if "低频过多" in spectrum["value"]:
            suggestions.append({
                "type": "warning",
                "title": "低频优化",
                "content": "低频能量过重，可能导致声音浑浊。建议使用高通滤波器在 80-100Hz 处适度衰减。"
            })
        elif "高频过多" in spectrum["value"]:
            suggestions.append({
                "type": "warning",
                "title": "高频优化",
                "content": "高频能量过重，可能听起来刺耳。建议在 8-12kHz 处适度衰减。"
            })
    else:
        suggestions.append({
            "type": "success",
            "title": "频谱平衡",
            "content": f"频谱分布{spectrum['details']}。"
        })
    
    dynamic = metrics["dynamicRange"]
    if dynamic["status"] == "warning":
        if "压缩过度" in dynamic["details"]:
            suggestions.append({
                "type": "warning",
                "title": "动态范围",
                "content": "动态范围过小，压缩过度。建议减少压缩器的压缩比，或提高阈值。"
            })
        else:
            suggestions.append({
                "type": "tip",
                "title": "动态范围",
                "content": "动态范围较大。建议使用适度的压缩或限幅来控制峰值。"
            })
    else:
        suggestions.append({
            "type": "success",
            "title": "动态范围",
            "content": f"{dynamic['details']}。"
        })
    
    noise = metrics["noiseFloor"]
    if noise["status"] in ["warning", "poor"]:
        suggestions.append({
            "type": "warning",
            "title": "底噪处理",
            "content": f"{noise['details']}。建议使用降噪插件或门限处理。"
        })
    else:
        suggestions.append({
            "type": "success",
            "title": "底噪控制",
            "content": f"{noise['details']}。"
        })
    
    return suggestions


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """分析上传的音频文件"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            audio_data, sample_rate = librosa.load(tmp_path, sr=None)
            
            if len(audio_data) == 0:
                raise HTTPException(status_code=400, detail="音频文件为空")
            
            loudness_metrics = calculate_loudness(audio_data, sample_rate)
            spectrum_metrics = calculate_spectrum(audio_data, sample_rate)
            dynamic_metrics = calculate_dynamic_range(audio_data, sample_rate)
            noise_metrics = calculate_noise_floor(audio_data, sample_rate)
            
            metrics = {
                "loudness": loudness_metrics,
                "spectrum": spectrum_metrics,
                "dynamicRange": dynamic_metrics,
                "noiseFloor": noise_metrics
            }
            
            suggestions = generate_suggestions(metrics)
            
            overall_score = (
                loudness_metrics["score"] * 0.3 +
                spectrum_metrics["score"] * 0.25 +
                dynamic_metrics["score"] * 0.25 +
                noise_metrics["score"] * 0.2
            )
            
            return {
                "success": True,
                "metrics": metrics,
                "suggestions": suggestions,
                "overallScore": round(overall_score, 1)
            }
            
        finally:
            import os
            os.unlink(tmp_path)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"分析失败：{str(e)}")


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "message": "Audio Analyzer API is running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
