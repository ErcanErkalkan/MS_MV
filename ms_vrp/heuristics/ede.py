import numpy as np
from sklearn.cluster import KMeans
from .encoding import random_keys_encode, mutate_keys
from .decoding import decode_keys_to_schedule
from .feasibility import evaluate_schedule


def partition_customers(instance, R=None, seed=0):
    if R is None:
        R = instance.shifts
    feats = np.column_stack(
        [instance.cust["x"], instance.cust["y"], (instance.cust["a"] + instance.cust["b"]) / 2.0]
    )
    km = KMeans(n_clusters=min(R, len(feats)), n_init=10, random_state=seed)
    labels = km.fit_predict(feats)
    return labels


def deterministic_seeding(instance, labels):
    """Basit küme başına deterministik tohumlama (erken TW’ye göre sıralama)."""
    routes = {(k, s): [] for k in range(instance.m) for s in range(instance.shifts)}
    cluster_ids = np.unique(labels)
    s_iter = 0
    for cid in cluster_ids:
        idxs = np.where(labels == cid)[0]
        # round-robin ile shift seç
        s = s_iter % instance.shifts
        s_iter += 1
        # naive: en erken pencereye göre sırala
        order = idxs[np.argsort(instance.cust.iloc[idxs]["a"].to_numpy())]
        # araçlara round-robin (temel kapasite gözeterek)
        k_iter = 0
        load = 0.0
        for j in order:
            dem = float(instance.cust.iloc[j].demand)
            k = k_iter % instance.m
            if dem > instance.capacity:
                continue
            routes[(k, s)].append(j + 1)
            load += dem
            if load > 0.7 * instance.capacity:
                k_iter += 1
                load = 0.0
    return routes


def population_diversity(keys_pop):
    arr = np.stack(keys_pop, axis=0)
    # anahtarların std'si çeşitlilik vekili
    return float(np.std(arr))


def adapt_params(div, F_range=(0.5, 0.9), CR_range=(0.7, 1.0)):
    # Çeşitlilik düşükse F↑ CR↓, tersi durumda nominale yakın
    F = F_range[0] + (F_range[1] - F_range[0]) * min(1.0, max(0.0, 1.0 - div))
    CR = CR_range[0] + (CR_range[1] - CR_range[0]) * min(1.0, max(0.0, div))
    return F, CR


# ---------- LNS yardımcıları ----------

def _route_tw_violation(instance, seq):
    """Basit zaman penceresi ihlali simülasyonu (saat cinsinden toplam fazla)."""
    if not seq:
        return 0.0
    time = 8.0
    last = 0
    viol = 0.0
    for cid in seq:
        row = instance.cust.iloc[cid - 1]
        a = float(row.a) / 60.0
        b = float(row.b) / 60.0
        service = float(row.service) / 60.0
        travel = float(instance.T[last][cid])
        time = max(time + travel, a)
        if time > b:
            viol += (time - b)
        time += service
        last = cid
    return viol


def _best_insertion(instance, sch, cid, weights):
    """Çıkarılan müşteriyi tüm (k,s) ve pozisyonlara deneyip,
    delta mesafe + TW ihlal artışı skoruna göre en iyi yere yerleştirir."""
    D = instance.D
    best = None

    for ks, seq in sch.items():
        # Var olan rotanın TW ihlali (baz)
        base_viol = _route_tw_violation(instance, seq)
        for pos in range(len(seq) + 1):
            prev_node = 0 if pos == 0 else seq[pos - 1]
            next_node = 0 if pos == len(seq) else seq[pos]
            # delta mesafe (depo/sonraki düğüm yaklaşımı)
            delta_cost = D[prev_node][cid] + D[cid][next_node] - D[prev_node][next_node]
            # TW ihlal değişimi (yaklaşık)
            seq2 = seq[:pos] + [cid] + seq[pos:]
            new_viol = _route_tw_violation(instance, seq2)
            tw_pen = max(0.0, new_viol - base_viol)
            # ağırlıklı skor: TW ihlalini güçlü cezalandır, sonra mesafe
            score = 1000.0 * tw_pen + delta_cost
            if (best is None) or (score < best[0]):
                best = (score, ks, pos)

    if best is None:
        # güvenli geri dönüş: ilk rotanın sonuna ekle
        ks = list(sch.keys())[0]
        sch[ks].append(cid)
    else:
        _, ks, pos = best
        sch[ks].insert(pos, cid)


def boundary_lns(instance, keys_pop, weights, penalty_shift, fraction=0.2, seed=0):
    """Sınır odaklı LNS: kuyruktan bir kısmını çıkar, en iyi fizibil ekleme ile geri yerleştir."""
    rng = np.random.default_rng(seed)
    for i in range(len(keys_pop)):
        sch = decode_keys_to_schedule(instance, keys_pop[i])
        for ks, seq in list(sch.items()):
            if len(seq) <= 2:
                continue
            r = max(1, int(fraction * len(seq)))
            removed = seq[-r:]
            sch[ks] = seq[:-r]
            for cid in removed:
                _best_insertion(instance, sch, cid, weights)

        # rotaları sıraya döküp anahtarları yeniden kodla
        order = []
        for _ks, _seq in sch.items():
            order.extend(_seq)
        if order:
            new_keys = keys_pop[i].copy()
            step = 1.0 / len(order)
            for pos, cid in enumerate(order):
                new_keys[cid - 1, 0] = (pos * step) % 1.0
            keys_pop[i] = new_keys
    return keys_pop


def _is_better(f_new, f_old):
    """Feasibility-first karşılaştırma."""
    # önce fizibil olanı tercih et
    if f_new["penalty"] == 0 and f_old["penalty"] > 0:
        return True
    if f_new["penalty"] == 0 and f_old["penalty"] == 0:
        return f_new["obj"] <= f_old["obj"]
    if f_new["penalty"] > 0 and f_old["penalty"] > 0:
        return f_new["obj"] <= f_old["obj"]
    return False


def run_ede(instance, seed=0, pop=30, gens=50, weights=None, penalty_shift=1000.0, G_LNS=10):
    rng = np.random.default_rng(seed)

    # Böl ve deterministik tohumla (ilk bireyi bu sıraya yaklaştıracağız)
    labels = partition_customers(instance, R=instance.shifts, seed=seed)
    seed_routes = deterministic_seeding(instance, labels)

    # Popülasyonu başlat
    keys_pop = [random_keys_encode(instance.n, rng) for _ in range(pop)]

    # İlk bireyi tohum sırasına biasla
    bias = keys_pop[0].copy()
    pos = 0
    for ks, seq in seed_routes.items():
        for cid in seq:
            bias[cid - 1, 0] = (pos / max(1, instance.n)) % 1.0
            pos += 1
    keys_pop[0] = bias

    # Değerlendir
    fits = []
    for k in keys_pop:
        sch = decode_keys_to_schedule(instance, k)
        fits.append(evaluate_schedule(instance, sch, weights, penalty_shift))

    # Evrim
    for g in range(gens):
        div = population_diversity(keys_pop)
        F, CR = adapt_params(div)
        for i in range(pop):
            idxs = rng.choice([j for j in range(pop) if j != i], size=3, replace=False)
            donors = [keys_pop[idxs[0]], keys_pop[idxs[1]], keys_pop[idxs[2]]]
            trial = mutate_keys(keys_pop[i], F, donors, rng)
            if rng.random() < CR:
                sch_t = decode_keys_to_schedule(instance, trial)
                fit_t = evaluate_schedule(instance, sch_t, weights, penalty_shift)
                if _is_better(fit_t, fits[i]):
                    keys_pop[i] = trial
                    fits[i] = fit_t

        if (g + 1) % G_LNS == 0:
            keys_pop = boundary_lns(
                instance, keys_pop, weights, penalty_shift, fraction=0.2, seed=seed + g
            )
            # yeniden değerlendir
            for i in range(pop):
                sch = decode_keys_to_schedule(instance, keys_pop[i])
                fits[i] = evaluate_schedule(instance, sch, weights, penalty_shift)

    best = min(fits, key=lambda x: (x["penalty"] > 0, x["obj"]))
    return best
