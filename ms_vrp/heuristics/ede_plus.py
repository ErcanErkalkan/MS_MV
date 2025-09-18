import numpy as np
from copy import deepcopy

from ms_vrp.heuristics.encoding import random_keys_encode, mutate_keys
from ms_vrp.heuristics.decoding import decode_keys_to_schedule
from ms_vrp.heuristics.feasibility import evaluate_schedule


# ---------- yardımcılar ----------

# --- partitioning (E-DE+ kendi içinde) ---
import numpy as np
from sklearn.cluster import KMeans

def partition_customers(instance, R=None, seed=0):
    """x, y ve zaman penceresi ortasına göre K-Means ile R kümeye ayır."""
    if R is None:
        R = instance.shifts
    feats = np.column_stack([
        instance.cust['x'].to_numpy(),
        instance.cust['y'].to_numpy(),
        0.5*(instance.cust['a'].to_numpy()+instance.cust['b'].to_numpy())
    ])
    km = KMeans(n_clusters=min(R, len(feats)), n_init=10, random_state=seed)
    labels = km.fit_predict(feats)
    return labels

def _mid_tw(instance, cid):
    row = instance.cust.iloc[cid-1]
    return 0.5*(float(row.a) + float(row.b))  # dakikalar

def _delta_composite(instance, ks_seq, cid, pos, weights):
    """Basit marjinal: mesafe tabanlı yaklaşık delta (cost/energy/co2 orantılı)."""
    D = instance.D
    seq = ks_seq
    prev = 0 if pos == 0 else seq[pos-1]
    nxt  = 0 if pos == len(seq) else seq[pos]
    # Birçok projede cost/e/CO2 mesafe ile orantılı; detaylı modellerde yine de anlamlı bir sinyal.
    dd = float(D[prev][cid]) + float(D[cid][nxt]) - float(D[prev][nxt])
    w = (weights or {"cost":1.0,"energy":1.0,"co2":1.0})
    # Ağırlıklar aynı ölçekteyse dd yeter; ölçekli kombinasyon için dd'yi tek temsil olarak kullanıyoruz.
    return dd * (w.get("cost",1.0)+w.get("energy",1.0)+w.get("co2",1.0))

def _tw_slack_after_insert(instance, sch, ks, cid, pos):
    """Basit zaman yayılımıyla (yaklaşık) ekleme sonrası TW gecikme puanını ölç."""
    # Not: hızlı bir proxy (tam simülasyon yerine). Negatif (iyi) büyük; pozitif (kötü).
    # Burada seq2 için lokal yayılım yapıyoruz.
    seq = sch[ks]
    seq2 = seq[:pos] + [cid] + seq[pos:]
    # kaba hesap: ardışık geçişlerde 'gecikme - pencere üstü' toplamını tahmin et
    # decode_keys_to_schedule + evaluate_schedule tamı yapar ama pahalı; proxy yeterli.
    t = 8.0  # gün başlangıcı varsayımı; istersen instance.meta’dan al
    last = 0
    bad = 0.0
    for x in seq2:
        row = instance.cust.iloc[x-1]
        a = float(row.a)/60.0; b = float(row.b)/60.0; srv = float(row.service)/60.0
        t = max(t + float(instance.T[last][x]), a)
        if t > b:
            bad += (t-b)  # saat cinsinden gecikme
        t += srv
        last = x
    return -bad  # daha büyük daha iyi (negatif gecikme = 0; gecikme -> negatif skor)

def _best_insertion_lexi(instance, sch, cid, weights, penalty_shift):
    """Leksikografik: (TW slack ↓ ihlal) -> (Δcomposite ↓) -> (shift overflow artışı ↓).
       Burada shift overflow'ı proxy ile (pos uzaklığı) çok basit temsil ediyoruz."""
    best = None
    for ks, seq in sch.items():
        # aday pozisyonları kısıtlı tara (hız için)
        span = max(1, (len(seq)+1)//5)
        cand_positions = list(range(0, len(seq)+1, span))
        if (len(seq)) not in cand_positions: cand_positions.append(len(seq))
        for pos in cand_positions:
            slack_score = _tw_slack_after_insert(instance, sch, ks, cid, pos)
            dcomp       = _delta_composite(instance, seq, cid, pos, weights)
            # Shift overflow proxy: sınırdan uzaklık (sonlara eklemek overflow riskini arttırabilir)
            over_proxy  = (pos / max(1,len(seq)))  # [0,1]
            key = ( -slack_score, dcomp, over_proxy )
            if (best is None) or (key < best[0]):
                best = (key, ks, pos)
    if best is None:
        # fallback: ilk route'a sona
        ks = list(sch.keys())[0]
        return ks, len(sch[ks])
    _, ks, pos = best
    return ks, pos

def _deterministic_seed(instance, labels, weights, penalty_shift):
    """Gelişmiş deterministik tohum: her kümede erken TW ve yakınlıkla ekleme."""
    routes = { (k,s): [] for k in range(instance.m) for s in range(instance.shifts) }
    cluster_ids = np.unique(labels)
    s_iter = 0; k_iter = 0; load = { (k,s): 0.0 for k in range(instance.m) for s in range(instance.shifts) }
    for cid in cluster_ids:
        idxs = np.where(labels==cid)[0]
        # Erken TW ortası önce
        order = idxs[np.argsort([_mid_tw(instance, j+1) for j in idxs])]
        for j in order:
            dem = float(instance.cust.iloc[j].demand)
            # basit kapasite kontrolü
            placed = False
            # shift round-robin
            for trial in range(instance.shifts*instance.m):
                s = (s_iter + trial) % instance.shifts
                k = (k_iter + trial) % instance.m
                if dem > instance.capacity: 
                    placed = True; break  # imkânsız talebi şimdilik atla
                ks = (k,s)
                # ekleme yeri seç
                ks2, pos = _best_insertion_lexi(instance, routes, j+1, weights, penalty_shift)
                routes[ks2].insert(pos, j+1)
                placed = True
                break
            if placed:
                s_iter += 1
                if sum([len(v) for v in routes.values()]) % max(1, instance.n//10) == 0:
                    k_iter += 1
    return routes

def _keys_from_schedule(instance, sch, base_keys):
    order = []
    for _, seq in sch.items():
        order.extend(seq)
    new_keys = base_keys.copy()
    if order:
        step = 1.0/len(order)
        for pos, cid in enumerate(order):
            new_keys[cid-1,0] = (pos*step) % 1.0
    return new_keys

def _population_diversity(keys_pop):
    arr = np.stack(keys_pop, axis=0)
    return float(np.std(arr))

def _overlap_diversity(s1, s2):
    # rota-kenar benzerliği kaba ölçütü: ortak müşteri sıralarında kenar payı
    def edges(s):
        E=set()
        for seq in s.values():
            last=0
            for x in seq:
                E.add((last,x)); last=x
            E.add((last,0))
        return E
    e1, e2 = edges(s1), edges(s2)
    if not e1 or not e2: return 1.0
    inter = len(e1 & e2); uni = len(e1 | e2)
    return 1.0 - inter/max(1,uni)

def _local_refine(instance, sch, weights, penalty_shift, iters=40, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    def evalS(S): return evaluate_schedule(instance, S, weights, penalty_shift)
    bestS = deepcopy(sch); bestF = evalS(bestS)
    for _ in range(iters):
        keys = list(bestS.keys())
        ks = keys[int(rng.integers(0,len(keys)))]
        seq = bestS[ks]
        if len(seq) < 2: continue
        op = int(rng.integers(0,3))
        cand = deepcopy(bestS)
        if op==0:
            i = int(rng.integers(0,len(seq))); j = int(rng.integers(0,len(seq)))
            if i!=j: x=cand[ks].pop(i); cand[ks].insert(j,x)
        elif op==1:
            i = int(rng.integers(0,len(seq))); j = int(rng.integers(0,len(seq)))
            cand[ks][i],cand[ks][j]=cand[ks][j],cand[ks][i]
        else:
            i = int(rng.integers(0,len(seq))); j = int(rng.integers(0,len(seq)))
            if i>j: i,j=j,i
            cand[ks] = cand[ks][:i]+list(reversed(cand[ks][i:j+1]))+cand[ks][j+1:]
        f = evalS(cand)
        # feasibility-first
        if (f["penalty"]==0 and bestF["penalty"]>0) or \
           (f["penalty"]==bestF["penalty"] and f["obj"]<=bestF["obj"]):
            bestS,bestF=cand,f
    return bestS, bestF

def _boundary_neighbors(instance, sch, tau_min=30.0):
    """Shift sınırına yakın müşterileri ve TW-ortası birbirine yakın komşuları döndür."""
    # sınır: rota sonundaki son ~tau_min dakika içinde olanlar (proxy: son 2 müşteri)
    boundary=set()
    for ks, seq in sch.items():
        boundary.update(seq[-2:] if len(seq)>=2 else seq)
    # benzer TW ortası ile genişlet
    mids = np.array([_mid_tw(instance, cid) for cid in range(1,instance.n+1)])
    B=list(boundary)
    neigh=set(B)
    for b in B:
        mb = _mid_tw(instance, b)
        close = np.where(np.abs(mids-mb) <= tau_min)[0]+1
        for c in close: neigh.add(int(c))
    return list(neigh)

def _shaw_lns(instance, keys, weights, penalty_shift, frac=0.15, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    sch = decode_keys_to_schedule(instance, keys)
    # ruin: sınır + benzer TW müşterilerinden bir altküme
    cand_list = _boundary_neighbors(instance, sch, tau_min=30.0)  # dak
    removed=set()
    for ks, seq in sch.items():
        if len(seq)<=2: continue
    R = max(1, int(frac*max(1, sum(len(v) for v in sch.values()))))
    cand_list = list(set(cand_list))
    if len(cand_list)<R:
        # genişlet
        allc = list(range(1, instance.n+1))
        rng.shuffle(allc)
        cand_list += allc[:(R-len(cand_list))]
    rng.shuffle(cand_list)
    take = cand_list[:R]
    # remove
    for ks, seq in sch.items():
        sch[ks] = [x for x in seq if x not in take]
    # recreate: leksikografik ekleme
    for cid in take:
        ks2,pos = _best_insertion_lexi(instance, sch, cid, weights, penalty_shift)
        sch[ks2].insert(pos, cid)
    return _keys_from_schedule(instance, sch, keys)

# ---------- ana algoritma: E-DE+ ----------

def run_ede_plus(instance, seed=0, pop=40, gens=30, weights=None, penalty_shift=1500.0, G_LNS=5):
    rng = np.random.default_rng(seed)

    # 1) Deterministik tohum
    labels = partition_customers(instance, R=instance.shifts, seed=seed)
    seed_routes = _deterministic_seed(instance, labels, weights, penalty_shift)

    # pop'u kur
    keys_pop = [random_keys_encode(instance.n, rng) for _ in range(pop)]
    # ilkini tohuma yaklaştır
    bias = keys_pop[0].copy()
    pos=0
    for _, seq in seed_routes.items():
        for cid in seq:
            bias[cid-1,0] = (pos / max(1, instance.n)) % 1.0; pos+=1
    keys_pop[0]=bias

    # jDE parametreleri (birey-bazlı)
    F_i  = np.full(pop, 0.7, dtype=float)
    CR_i = np.full(pop, 0.9, dtype=float)
    tauF, tauCR = 0.1, 0.1
    Fmin, Fmax = 0.5, 0.95
    CRmin, CRmax = 0.6, 1.0

    # ilk değerlendirme
    fits=[]
    sch_cache=[]
    for k in keys_pop:
        sch = decode_keys_to_schedule(instance, k)
        sch_cache.append(sch)
        fits.append(evaluate_schedule(instance, sch, weights, penalty_shift))

    best = min(range(pop), key=lambda i: (fits[i]["penalty"]>0, fits[i]["obj"]))
    best_fit = deepcopy(fits[best]); best_keys = keys_pop[best].copy()
    stagnation=0

    for g in range(gens):
        div = _population_diversity(keys_pop)
        for i in range(pop):
            # jDE: F/CR kendi kendine ayarla
            if rng.random() < tauF:
                F_i[i] = Fmin + rng.random()*(Fmax-Fmin)
            if rng.random() < tauCR:
                CR_i[i] = CRmin + rng.random()*(CRmax-CRmin)

            # DE/rand/1 mutasyon
            idxs = rng.choice([j for j in range(pop) if j!=i], size=3, replace=False)
            donors = [keys_pop[idxs[0]], keys_pop[idxs[1]], keys_pop[idxs[2]]]
            trial = mutate_keys(keys_pop[i], F_i[i], donors, rng)

            # Basit karışım (crossover) – anahtarların bir kısmını al
            mask = (rng.random(trial.shape) < CR_i[i])
            cand = np.where(mask, trial, keys_pop[i])
            cand = np.mod(cand, 1.0)

            # Decode & hızlı yerel iyileştirme (kısa)
            sch = decode_keys_to_schedule(instance, cand)
            sch2, f2 = _local_refine(instance, sch, weights, penalty_shift, iters=20, rng=rng)

            # Seçim: feasibility-first
            f1 = fits[i]
            if (f2["penalty"]==0 and f1["penalty"]>0) or \
               (f2["penalty"]==f1["penalty"] and f2["obj"]<=f1["obj"]):
                keys_pop[i] = _keys_from_schedule(instance, sch2, cand)
                sch_cache[i] = sch2
                fits[i] = f2

        # Adaptif LNS: durgunlukta daha agresif ruin
        if (g+1) % G_LNS == 0:
            prev_best = best_fit["obj"]
            frac = 0.12 + 0.08*min(1.0, stagnation/5)  # 0.12..0.20
            for i in range(pop):
                keys_pop[i] = _shaw_lns(instance, keys_pop[i], weights, penalty_shift, frac=frac, rng=rng)
                sch = decode_keys_to_schedule(instance, keys_pop[i])
                # kısa hill-climb
                sch2, f2 = _local_refine(instance, sch, weights, penalty_shift, iters=30, rng=rng)
                keys_pop[i] = _keys_from_schedule(instance, sch2, keys_pop[i])
                fits[i] = evaluate_schedule(instance, sch2, weights, penalty_shift)

            best = min(range(pop), key=lambda i: (fits[i]["penalty"]>0, fits[i]["obj"]))
            if (fits[best]["penalty"]==0 and best_fit["penalty"]>0) or \
               (fits[best]["penalty"]==best_fit["penalty"] and fits[best]["obj"]<best_fit["obj"]-1e-9):
                best_fit = deepcopy(fits[best]); best_keys = keys_pop[best].copy(); stagnation=0
            else:
                stagnation += 1
        else:
            # nesil sonu en iyiyi güncelle
            best = min(range(pop), key=lambda i: (fits[i]["penalty"]>0, fits[i]["obj"]))
            if (fits[best]["penalty"]==0 and best_fit["penalty"]>0) or \
               (fits[best]["penalty"]==best_fit["penalty"] and fits[best]["obj"]<best_fit["obj"]-1e-9):
                best_fit = deepcopy(fits[best]); best_keys = keys_pop[best].copy(); stagnation=0
            else:
                stagnation += 1

        # Çok düşen çeşitlilikte mini-restart (yalnızca birkaçı)
        if div < 0.03 and stagnation >= 2:
            for i in rng.choice(range(pop), size=max(1,pop//6), replace=False):
                keys_pop[i] = random_keys_encode(instance.n, rng)
                sch = decode_keys_to_schedule(instance, keys_pop[i])
                fits[i] = evaluate_schedule(instance, sch, weights, penalty_shift)

    return best_fit
