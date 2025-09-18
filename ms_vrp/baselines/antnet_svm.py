
import numpy as np
from .common import schedule_from_keys, keys_from_schedule, best_insertion, boundary_lns, better, evaluate_schedule
from ms_vrp.heuristics.encoding import random_keys_encode
from sklearn.svm import LinearSVC

def _ensure_binary_labels(X_rows, y_rows):
    """Eğitim örneklerinden mutlaka iki sınıf üret.
    1) Zaten 2+ sınıf varsa: olduğu gibi döndür.
    2) Tek sınıfsa: dd (ilk özellik) medyanına göre yeniden etiketle.
    3) Hâlâ tek sınıfsa: sentetik iki örnek ekle (0 ve 1)."""
    X = np.array(X_rows, dtype=float) if len(X_rows) else np.zeros((0,3), dtype=float)
    y = np.array(y_rows, dtype=int) if len(y_rows) else np.zeros((0,), dtype=int)

    if len(np.unique(y)) >= 2:
        return X, y

    if X.shape[0] == 0:
        # hiçbir örnek yoksa 2 sentetik nokta
        X = np.array([[0.0, 0.0, 0.0],
                      [1.0, 1.0, 1.0]], dtype=float)
        y = np.array([0, 1], dtype=int)
        return X, y

    # dd = X[:,0] medyan eşiği
    dd = X[:, 0]
    thr = float(np.median(dd))
    y2 = (dd < thr).astype(int)
    if len(np.unique(y2)) >= 2:
        return X, y2

    # son çare: sentetik iki örnek ekle
    base = X[0].copy()
    synth0 = base.copy()
    synth1 = base.copy(); synth1[0] = base[0] - 1.0  # daha iyi (küçük dd) gibi varsay
    X = np.vstack([X, synth0, synth1])
    y2 = np.concatenate([y2, [0, 1]]).astype(int)
    return X, y2

def _fit_linear_svc_safe(X, y):
    """LinearSVC eğitimini güvenli çalıştır: tek sınıfı medyanla böl, yine olmazsa sentetik ekle."""
    Xb, yb = _ensure_binary_labels(X, y)
    try:
        clf = LinearSVC(max_iter=2000, class_weight='balanced').fit(Xb, yb)
        return clf
    except Exception:
        # son çare: iki sabit örnekle eğit
        Xf = np.array([[0.0, 0.0, 0.0],
                       [1.0, 1.0, 1.0]], dtype=float)
        yf = np.array([0, 1], dtype=int)
        return LinearSVC(max_iter=1000, class_weight='balanced').fit(Xf, yf)

def _score_with_clf(clf, feat_row):
    """Karar skoru: varsa decision_function, yoksa tahmin (0/1)."""
    feat = np.asarray(feat_row, dtype=float).reshape(1, -1)
    if hasattr(clf, "decision_function"):
        s = clf.decision_function(feat)
        return float(s.ravel()[0])
    # fallback: predict => {0,1} (1 daha iyi kabul)
    return float(clf.predict(feat)[0])

def run_antnet_svm(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, lns_period=5):
    rng = np.random.default_rng(seed)
    from ms_vrp.heuristics.encoding import random_keys_encode

    P = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    F = [evaluate_schedule(instance, schedule_from_keys(instance, k), weights, penalty_shift) for k in P]

    # --- bootstrap: ekleme örnekleri topla
    X, y = [], []
    for i in range(min(pop, 8)):
        sch = schedule_from_keys(instance, P[i])
        for ks, seq in list(sch.items()):
            if not seq:
                continue
            # son birkaç müşteri için 3 rastgele pozisyon dene
            tail = seq[-min(3, len(seq)):]
            for cid in tail:
                for _ in range(3):
                    pos = int(rng.integers(0, len(seq)+1))
                    prev = 0 if pos == 0 else seq[pos-1]
                    nxt  = 0 if pos == len(seq) else seq[pos]
                    dd   = float(instance.D[prev][cid]) + float(instance.D[cid][nxt]) - float(instance.D[prev][nxt])
                    mid  = (float(instance.cust.iloc[cid-1].a) + float(instance.cust.iloc[cid-1].b)) / 2.0
                    feat = [dd, pos / max(1, len(seq)), mid / (18*60.0)]
                    X.append(feat)
                    # basit kural: daha küçük dd "daha iyi" → 1
                    y.append(1 if dd < 0 else 0)

    clf = _fit_linear_svc_safe(X, y)

    for g in range(gens):
        # Ant-benzeri yeniden inşa: SVM ile yer seçimi
        for _ in range(max(1, pop//6)):
            idx = int(rng.integers(0, pop))
            sch = schedule_from_keys(instance, P[idx])

            # sınır müşterileri "destroy" et
            for ks, seq in list(sch.items()):
                if len(seq) <= 2:
                    continue
                r = max(1, len(seq)//5)
                removed = seq[-r:]
                sch[ks] = seq[:-r]
                for cid in removed:
                    # aday yerleri SVM ile puanla, en yüksek skoru seç
                    best_score, best_place = -1e18, (None, None)
                    for ks2, seq2 in sch.items():
                        # (hesabı makul tutmak için) sınırlı pozisyon taraması
                        cand_positions = range(0, len(seq2)+1, max(1, (len(seq2)+1)//4))
                        if (len(seq2)+1-1) not in cand_positions:
                            cand_positions = list(cand_positions) + [len(seq2)]
                        for pos in cand_positions:
                            prev = 0 if pos == 0 else seq2[pos-1]
                            nxt  = 0 if pos == len(seq2) else seq2[pos]
                            dd   = float(instance.D[prev][cid]) + float(instance.D[cid][nxt]) - float(instance.D[prev][nxt])
                            mid  = (float(instance.cust.iloc[cid-1].a) + float(instance.cust.iloc[cid-1].b)) / 2.0
                            feat = [dd, pos / max(1, len(seq2)), mid / (18*60.0)]
                            s = _score_with_clf(clf, feat)
                            if s > best_score:
                                best_score, best_place = s, (ks2, pos)
                    ks2, pos = best_place if best_place != (None, None) else (list(sch.keys())[0], len(list(sch.values())[0]))
                    sch[ks2].insert(pos, cid)

            f = evaluate_schedule(instance, sch, weights, penalty_shift)
            if better(f, F[idx]):
                P[idx] = keys_from_schedule(instance, sch, P[idx]); F[idx] = f

        # periyodik LNS + yeniden eğitim
        if (g+1) % lns_period == 0:
            P = boundary_lns(instance, P, weights, penalty_shift, frac=0.15, rng=rng)
            # yeni örneklerle yeniden eğit
            X2, y2 = [], []
            for i in range(min(pop, 10)):
                sch = schedule_from_keys(instance, P[i])
                for ks, seq in list(sch.items()):
                    if not seq: continue
                    cid = seq[-1]
                    for pos in range(0, min(3, len(seq))):
                        prev = 0 if pos == 0 else seq[pos-1]
                        nxt  = seq[pos] if pos < len(seq) else 0
                        dd   = float(instance.D[prev][cid]) + float(instance.D[cid][nxt]) - float(instance.D[prev][nxt])
                        mid  = (float(instance.cust.iloc[cid-1].a) + float(instance.cust.iloc[cid-1].b)) / 2.0
                        X2.append([dd, pos / max(1, len(seq)), mid / (18*60.0)])
                        y2.append(1 if dd < 0 else 0)
            if len(X2) >= 2:
                clf = _fit_linear_svc_safe(X2, y2)

    return min(F, key=lambda x: (x['penalty']>0, x['obj']))
