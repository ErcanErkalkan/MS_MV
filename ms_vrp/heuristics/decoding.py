import numpy as np

def decode_keys_to_schedule(instance, keys):
    """
    Anahtarları rota listesine çevirir.
    İyileştirme: her eklemede DEPOT yerine SON DÜĞÜMDEN git.
    Mesafe kontrolünde dönüş (cid -> depot) eklenerek üst sınır kontrol edilir.
    """
    order = np.argsort(keys[:, 0])
    shift_pref = np.clip((keys[:, 1] * instance.shifts).astype(int), 0, instance.shifts - 1)

    routes = {(k, s): [] for k in range(instance.m) for s in range(instance.shifts)}
    cur_load = {(k, s): 0.0 for k in range(instance.m) for s in range(instance.shifts)}
    cur_time = {(k, s): 8.0 for k in range(instance.m) for s in range(instance.shifts)}  # 08:00 başlangıç
    cur_dist = {(k, s): 0.0 for k in range(instance.m) for s in range(instance.shifts)}

    for idx in order:
        row = instance.cust.iloc[idx]
        a = float(row.a) / 60.0
        b = float(row.b) / 60.0
        demand = float(row.demand)
        service = float(row.service) / 60.0
        cid = int(idx + 1)

        placed = False
        prefs = [shift_pref[idx]] + [s for s in range(instance.shifts) if s != shift_pref[idx]]
        for s in prefs:
            for k in range(instance.m):
                if cur_load[(k, s)] + demand > instance.capacity:
                    continue

                # Son düğümden git
                last = 0 if not routes[(k, s)] else routes[(k, s)][-1]
                travel = float(instance.T[last][cid])
                t_arrive = max(a, cur_time[(k, s)] + travel)
                if t_arrive > b:
                    continue
                t_leave = t_arrive + service

                # Mesafe kontrolü: mevcut + (last->cid) + (cid->depot) üst sınırı aşmasın
                new_dist = cur_dist[(k, s)] + float(instance.D[last][cid])
                if new_dist + float(instance.D[cid][0]) > instance.max_dist:
                    continue

                # Yerleştir
                routes[(k, s)].append(cid)
                cur_load[(k, s)] += demand
                cur_time[(k, s)] = t_leave
                cur_dist[(k, s)] = new_dist
                placed = True
                break
            if placed:
                break

        if not placed:
            # Fallback: en az yükteki (k,s)'ye ekle (değerlendirme aşamasında ceza gelebilir)
            k0, s0 = 0, 0
            routes[(k0, s0)].append(cid)

    return routes
