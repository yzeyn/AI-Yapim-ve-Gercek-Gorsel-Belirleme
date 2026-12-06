"""Klasik görüntü işleme özellikleri.

Yapay zeka ile üretilmiş görsellerin bilinen izleri:
  * Frekans alanı: üretici ağların yukarı örnekleme (upsampling) katmanları yüksek
    frekanslarda anormal enerji / periyodik tepeler bırakır  -> FFT radyal spektrum
  * Gürültü: gerçek fotoğraflarda sensör gürültüsü bulunur, AI görselleri daha
    "temiz" veya farklı istatistikli gürültüye sahiptir      -> gürültü kalıntısı
  * Doku: aşırı pürüzsüz yüzeyler, tekrarlayan desenler        -> LBP, GLCM
  * Renk: AI görsellerinde doygunluk ve renk canlılığı genelde yüksektir -> HSV, renklilik
  * Keskinlik / kenarlar                                       -> Laplace varyansı, Canny
"""
import cv2
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

N_FFT_BINS = 24


def _radial_spectrum(gray: np.ndarray, n_bins: int = N_FFT_BINS) -> np.ndarray:
    """Log-genlik spektrumunun azimut ortalaması (merkezden uzaklığa göre)."""
    win = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    f = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.log1p(np.abs(f))
    h, w = mag.shape
    y, x = np.indices(mag.shape)
    r = np.hypot(x - w / 2, y - h / 2)
    r = r / r.max()
    bins = np.minimum((r * n_bins).astype(int), n_bins - 1)
    prof = np.bincount(bins.ravel(), mag.ravel(), n_bins) / np.bincount(bins.ravel(), minlength=n_bins)
    return prof / (prof[0] + 1e-8)  # parlaklıktan bağımsız olsun


def _noise_features(gray_u8: np.ndarray) -> list:
    """Görüntü - medyan filtreli hali = gürültü kalıntısı; istatistikleri."""
    residual = gray_u8.astype(np.float32) - cv2.medianBlur(gray_u8, 3).astype(np.float32)
    r = residual.ravel()
    return [r.std(), np.abs(r).mean(), skew(r), kurtosis(r),
            (np.abs(r) < 1).mean()]  # neredeyse sıfır gürültü oranı


def _texture_features(gray_u8: np.ndarray) -> list:
    lbp = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)

    q = (gray_u8 // 8).astype(np.uint8)  # 32 gri seviye
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    glcm_f = [graycoprops(glcm, p).mean() for p in
              ("contrast", "homogeneity", "energy", "correlation", "dissimilarity")]
    return list(lbp_hist) + glcm_f


def _color_features(rgb: np.ndarray) -> list:
    rgb_f = rgb.astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    feats = []
    for c in range(3):
        feats += [rgb_f[..., c].mean(), rgb_f[..., c].std()]
    feats += [hsv[..., 1].mean(), hsv[..., 1].std(), hsv[..., 2].mean(), hsv[..., 2].std()]
    # Hasler-Süsstrunk renklilik ölçütü
    rg = rgb_f[..., 0] - rgb_f[..., 1]
    yb = 0.5 * (rgb_f[..., 0] + rgb_f[..., 1]) - rgb_f[..., 2]
    feats.append(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    # Kanallar arası korelasyon (gerçek kameralarda demosaicing nedeniyle yüksek)
    flat = rgb_f.reshape(-1, 3).T
    cc = np.corrcoef(flat + 1e-3 * np.random.default_rng(0).standard_normal(flat.shape))
    feats += [cc[0, 1], cc[0, 2], cc[1, 2]]
    return feats


def _sharpness_features(gray_u8: np.ndarray) -> list:
    lap = cv2.Laplacian(gray_u8, cv2.CV_64F)
    edges = cv2.Canny(gray_u8, 100, 200)
    gx = cv2.Sobel(gray_u8, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray_u8, cv2.CV_64F, 0, 1)
    grad = np.hypot(gx, gy)
    return [lap.var(), (edges > 0).mean(), grad.mean(), grad.std()]


def extract_features(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 görüntüden (H, W, 3) sabit uzunlukta özellik vektörü çıkarır."""
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0
    spec = _radial_spectrum(gray)
    hf_ratio = spec[N_FFT_BINS * 2 // 3:].mean() / (spec[:N_FFT_BINS // 3].mean() + 1e-8)
    feats = (list(spec) + [hf_ratio]
             + _noise_features(gray_u8)
             + _texture_features(gray_u8)
             + _color_features(rgb)
             + _sharpness_features(gray_u8))
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))


FEATURE_NAMES = (
    [f"fft_{i}" for i in range(N_FFT_BINS)] + ["fft_hf_ratio"]
    + ["noise_std", "noise_absmean", "noise_skew", "noise_kurt", "noise_zero_ratio"]
    + [f"lbp_{i}" for i in range(10)]
    + ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_dissimilarity"]
    + ["r_mean", "r_std", "g_mean", "g_std", "b_mean", "b_std",
       "sat_mean", "sat_std", "val_mean", "val_std", "colorfulness",
       "corr_rg", "corr_rb", "corr_gb"]
    + ["laplacian_var", "edge_density", "grad_mean", "grad_std"]
)
