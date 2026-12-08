# EDA de dinamica temporal y aleatoriedad, persistencia y vida media de IV y HV, prima de volatilidad,
# estacionariedad, estacionalidad, saltos por reportes, random walk y predictibilidad de los cambios de IV
# vol_history de todas las acciones, precios de Yahoo para la muestra de 200 acciones (semilla 42)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, stats, tracking  # noqa: E402

DAILY_START = "2025-01-01"
MIN_OBS = 200
CRUSH = -0.15
N_SPEARMAN = 20_000


def load_vh() -> pd.DataFrame:
    vh = data.load_vol_history(columns=["date", "act_symbol", "hv_current", "iv_current", "iv_year_high",
                                        "iv_year_low"])
    vh["date"] = vh["date"].astype("datetime64[ms]")
    vh = vh[(vh["iv_current"] > 0.01) & (vh["hv_current"] > 0.01)].sort_values(["act_symbol", "date"])
    vh["log_iv"] = np.log(vh["iv_current"])
    vh["log_hv"] = np.log(vh["hv_current"])
    vh["gap"] = vh.groupby("act_symbol")["date"].diff().dt.days
    vh["d_log_iv"] = vh.groupby("act_symbol")["log_iv"].diff()
    vh["d_log_hv"] = vh.groupby("act_symbol")["log_hv"].diff()
    return vh


def per_symbol(vh: pd.DataFrame, fn, col: str, min_obs: int = MIN_OBS) -> pd.DataFrame:
    rows = []
    for s, g in vh.groupby("act_symbol"):
        x = g[col].dropna().to_numpy(float)
        if len(x) >= min_obs:
            rows.append({"act_symbol": s, **fn(x)})
    return pd.DataFrame(rows)


def main() -> None:
    params = {"daily_start": DAILY_START, "min_obs": MIN_OBS, "umbral_caida_iv": CRUSH, "seed": vc.SEED,
              "n_symbols_precios": vc.N_SYMBOLS, "n_spearman": N_SPEARMAN}
    with tracking.run("eda_vars_dinamica", params=params) as r:
        with r.step("carga"):
            vh = load_vh()
            daily = vh[vh["date"] >= DAILY_START].copy()
            # cambios de un dia habil, sin cruzar fines de semana largos
            daily_1d = daily[daily["gap"].isin([1, 3])]
            fred = vc.rates()[["date", "vixcls"]]
            r.log_data(filas_vh=len(vh), acciones=int(vh["act_symbol"].nunique()), filas_diarias=len(daily))

        with r.step("frecuencia"):
            gaps = pd.crosstab(vh["date"].dt.year, vh["gap"].clip(upper=8), normalize="index").round(3)
            vc.save_table(gaps, "din_gaps_por_anio")
            sd_gap = vh[vh["gap"].between(1, 7)].groupby("gap")["d_log_iv"].agg(["std", "size"])
            print("gaps por anio", gaps.to_string())
            print("desvio de dlogIV por gap\n", sd_gap.to_string())
            vc.save_table(sd_gap, "din_desvio_por_gap")

        with r.step("persistencia"):
            nl = 20
            acf_iv = np.array([vc.acf(g["log_iv"].to_numpy(), nl) for _, g in daily.groupby("act_symbol")
                               if len(g) >= MIN_OBS])
            acf_hv = np.array([vc.acf(g["log_hv"].to_numpy(), nl) for _, g in daily.groupby("act_symbol")
                               if len(g) >= MIN_OBS])
            acf_vrp = np.array([vc.acf((g["log_iv"] - g["log_hv"]).to_numpy(), nl)
                                for _, g in daily.groupby("act_symbol") if len(g) >= MIN_OBS])
            acf_div = np.array([vc.acf(g["d_log_iv"].dropna().to_numpy(), nl)
                                for _, g in daily_1d.groupby("act_symbol") if len(g) >= MIN_OBS])
            hl_iv = per_symbol(daily, vc.half_life, "log_iv")
            hl_hv = per_symbol(daily, vc.half_life, "log_hv")
            daily["log_vrp"] = daily["log_iv"] - daily["log_hv"]
            hl_vrp = per_symbol(daily, vc.half_life, "log_vrp")
            pers = {}
            for k, h in {"iv": hl_iv, "hv": hl_hv, "iv_sobre_hv": hl_vrp}.items():
                pers[k] = {"phi_mediana": float(h["phi"].median()),
                           "vida_media_mediana_dias_habiles": float(h["half_life"].median()),
                           "vida_media_p25": float(h["half_life"].quantile(0.25)),
                           "vida_media_p75": float(h["half_life"].quantile(0.75)), "acciones": len(h)}
            # panel con efecto fijo por accion, menos sesgo que por accion
            dm = daily.assign(x=daily["log_iv"] - daily.groupby("act_symbol")["log_iv"].transform("mean"))
            dm["x_lag"] = dm.groupby("act_symbol")["x"].shift()
            dm = dm.dropna(subset=["x", "x_lag"])
            phi_panel = float(np.sum(dm["x"] * dm["x_lag"]) / np.sum(dm["x_lag"] ** 2))
            pers["panel_phi_iv"] = phi_panel
            pers["panel_vida_media_iv"] = float(-np.log(2) / np.log(phi_panel))
            print(pers)
            fig, axes = plt.subplots(1, 2, figsize=(13, 4))
            lags = np.arange(nl + 1)
            for a, lab in [(acf_iv, "log IV"), (acf_hv, "log HV"), (acf_vrp, "log(IV/HV)"), (acf_div, "cambio de log IV")]:
                med = np.nanmedian(a, axis=0)
                axes[0].plot(lags, med, marker="o", ms=3, label=lab)
                axes[0].fill_between(lags, np.nanquantile(a, 0.25, axis=0), np.nanquantile(a, 0.75, axis=0),
                                     alpha=0.15)
            axes[0].axhline(0, color="black", lw=0.8)
            axes[0].set_xlabel("rezago (dias habiles, 2025 en adelante)")
            axes[0].set_ylabel("autocorrelacion (mediana entre acciones)")
            axes[0].set_title("Persistencia por accion")
            axes[0].legend()
            for h, lab in [(hl_iv, "IV"), (hl_hv, "HV"), (hl_vrp, "IV/HV")]:
                axes[1].hist(np.log10(h["half_life"].dropna().clip(0.5, 2000)), bins=50, alpha=0.5, label=lab)
            axes[1].set_xlabel("log10 vida media (dias habiles)")
            axes[1].set_ylabel("acciones")
            axes[1].set_title("Vida media de AR(1) por accion")
            axes[1].legend()
            vc.savefig(fig, "din_persistencia")

        with r.step("prima_volatilidad"):
            vh["vrp"] = vh["iv_current"] - vh["hv_current"]
            vh["anio"] = vh["date"].dt.year
            vrp_y = vh.groupby("anio").agg(vrp_mediana=("vrp", "median"),
                                          pct_iv_mayor=("vrp", lambda x: float((x > 0).mean())),
                                          iv_mediana=("iv_current", "median"), hv_mediana=("hv_current", "median"))
            vc.save_table(vrp_y, "din_vrp_por_anio")
            print(vrp_y.round(3).to_string())
            # IV de hoy contra la HV que se observa unos 30 dias corridos despues
            fut = vh[["act_symbol", "date", "hv_current"]].rename(columns={"date": "date_f", "hv_current": "hv_fut"})
            base = vh[["act_symbol", "date", "iv_current", "hv_current"]].copy()
            base["date_f"] = (base["date"] + pd.Timedelta(days=30)).astype("datetime64[ms]")
            base = pd.merge_asof(base.sort_values("date_f"), fut.sort_values("date_f"), on="date_f",
                                 by="act_symbol", direction="forward", tolerance=pd.Timedelta(days=4)).dropna()
            sub = base.sample(N_SPEARMAN, random_state=vc.SEED)
            ex = {"spearman_iv_hv_futura": stats.spearman_ci(np.log(sub["iv_current"]), np.log(sub["hv_fut"]),
                                                             n_boot=1000).to_dict(),
                  "spearman_hv_hv_futura": stats.spearman_ci(np.log(sub["hv_current"]), np.log(sub["hv_fut"]),
                                                             n_boot=1000).to_dict(),
                  "mediana_log_iv_sobre_hv_futura": float(np.median(np.log(base["iv_current"] / base["hv_fut"]))),
                  "pct_iv_mayor_hv_futura": float(100 * (base["iv_current"] > base["hv_fut"]).mean()),
                  "mae_log_iv": float(np.mean(np.abs(np.log(base["iv_current"] / base["hv_fut"])))),
                  "mae_log_hv": float(np.mean(np.abs(np.log(base["hv_current"] / base["hv_fut"])))),
                  "filas": len(base)}
            lb = np.log(base["hv_fut"].to_numpy())
            X = np.column_stack([np.log(base["iv_current"]), np.log(base["hv_current"])])
            ex["r2_hv_fut_con_iv"] = vc.ols_r2(X[:, :1], lb)
            ex["r2_hv_fut_con_hv"] = vc.ols_r2(X[:, 1:], lb)
            ex["r2_hv_fut_con_ambas"] = vc.ols_r2(X, lb)
            print({k: (v["statistic"] if isinstance(v, dict) else v) for k, v in ex.items()})
            fig, axes = plt.subplots(1, 2, figsize=(13, 4))
            m = vh.groupby("date")[["iv_current", "hv_current"]].median()
            axes[0].plot(m.index, (m["iv_current"] - m["hv_current"]) * 100, lw=0.8, color="#3b6ea5")
            axes[0].axhline(0, color="black", lw=0.8)
            axes[0].set_ylabel("IV - HV mediana (puntos)")
            axes[0].set_title("Prima de volatilidad mediana entre acciones")
            x = np.log(vh["iv_current"] / vh["hv_current"]).clip(-2, 2)
            axes[1].hist(x, bins=120, color="#3b6ea5")
            axes[1].axvline(0, color="black", lw=0.8)
            axes[1].set_xlabel("log(IV / HV)")
            axes[1].set_ylabel("accion y fecha")
            axes[1].set_title(f"log(IV/HV), {100 * (x > 0).mean():.0f}% con IV mayor que HV")
            vc.savefig(fig, "din_prima_vol")

        with r.step("estacionariedad"):
            agg = vh.groupby("date").agg(log_iv=("log_iv", "median"), log_hv=("log_hv", "median"),
                                         n=("log_iv", "size"))
            agg = agg[agg["n"] > 500].join(fred.set_index("date"), how="left")
            agg["log_vrp"] = agg["log_iv"] - agg["log_hv"]
            agg["log_vix"] = np.log(agg["vixcls"])
            est = {}
            for c in ["log_iv", "log_hv", "log_vrp", "log_vix"]:
                x = agg[c].dropna().to_numpy()
                est[c] = {"adf": vc.adf(x), "kpss": vc.kpss(x), "adf_dif": vc.adf(np.diff(x)),
                          "kpss_dif": vc.kpss(np.diff(x))}
            rates = vc.rates().set_index("date")["dgs3mo"].dropna().to_numpy()
            est["dgs3mo"] = {"adf": vc.adf(rates), "kpss": vc.kpss(rates), "adf_dif": vc.adf(np.diff(rates)),
                             "kpss_dif": vc.kpss(np.diff(rates))}
            et = pd.DataFrame({k: {"adf_stat": v["adf"]["stat"], "adf_p": v["adf"]["p"], "kpss_stat": v["kpss"]["stat"],
                                   "kpss_p": v["kpss"]["p"], "adf_dif_p": v["adf_dif"]["p"],
                                   "kpss_dif_p": v["kpss_dif"]["p"]} for k, v in est.items()}).T
            vc.save_table(et, "din_estacionariedad")
            print(et.round(4).to_string())
            adf_sym = per_symbol(daily, lambda x: vc.adf(x, lags=5), "log_iv")
            est["pct_acciones_rechaza_raiz_unitaria_iv_diaria"] = float(100 * (adf_sym["p"] < 0.05).mean())
            print("acciones que rechazan raiz unitaria en log IV diaria", est[
                "pct_acciones_rechaza_raiz_unitaria_iv_diaria"])

        with r.step("estacionalidad"):
            d1 = daily_1d.copy()
            d1["dia"] = d1["date"].dt.day_name()
            wk = stats.kruskal_eps2(*[g["d_log_iv"].dropna().to_numpy() for _, g in d1.groupby("dia")])
            wk_tab = d1.groupby("dia")["d_log_iv"].agg(["mean", "median", "std", "size"])
            print("cambio de log IV por dia\n", wk_tab.round(4).to_string(), wk.effect)
            vc.save_table(wk_tab, "din_dia_semana")
            vh["mes"] = vh["date"].dt.month
            vh["dev"] = vh["log_iv"] - vh.groupby(["act_symbol", "anio"])["log_iv"].transform("mean")
            mo = vh.groupby("mes")["dev"].agg(["mean", "median", "size"])
            mk = stats.kruskal_eps2(*[g["dev"].dropna().sample(min(len(g), 50000), random_state=vc.SEED).to_numpy()
                                      for _, g in vh.groupby("mes")])
            print("desvio de log IV respecto de la media accion anio por mes\n", mo.round(4).to_string(), mk.effect)
            # si el patron mensual es estacional se tiene que repetir entre anios
            prof = vh[vh["anio"].between(2020, 2025)].groupby(["anio", "mes"])["dev"].mean().unstack()
            cc = prof.T.corr(method="spearman").to_numpy()
            mes_consistencia = float(np.nanmean(cc[np.triu_indices_from(cc, 1)]))
            vc.save_table(prof, "din_mes_por_anio")
            print("spearman medio entre perfiles mensuales de distintos anios", mes_consistencia)
            vc.save_table(mo, "din_mes")
            fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
            wt = wk_tab.reindex(order)
            axes[0].bar(["lun", "mar", "mie", "jue", "vie"], wt["mean"] * 100, color="#3b6ea5")
            axes[0].set_ylabel("cambio medio de log IV (%)")
            axes[0].set_title(f"Cambio diario de IV por dia (eps2 {wk.effect:.4f})")
            axes[1].bar(mo.index, mo["mean"] * 100, color="#3b6ea5")
            axes[1].set_xlabel("mes")
            axes[1].set_ylabel("log IV menos media de accion y anio (%)")
            axes[1].set_title(f"Estacionalidad anual de la IV (eps2 {mk.effect:.4f})")
            vc.savefig(fig, "din_estacionalidad")

        with r.step("reportes"):
            # caidas de IV de un dia como huella de reportes de ganancias, en la parte diaria
            # se descartan picos de un dia (la IV salta y vuelve), que son ruido de la fuente
            dd1 = daily.sort_values(["act_symbol", "date"]).copy()
            gg = dd1.groupby("act_symbol")["d_log_iv"]
            dd1["d_next"] = gg.shift(-1)
            dd1["d_prev"] = gg.shift(1)
            big = dd1[(dd1["d_log_iv"] < CRUSH) & dd1["gap"].isin([1, 3])]
            pct_rebote = float(100 * (big["d_next"] > 0.10).mean())
            ev = big[(big["d_next"].abs() < 0.08) & (big["d_prev"] < 0.15)][["act_symbol", "date"]]
            ev = ev.sort_values(["act_symbol", "date"])
            ev["sep"] = ev.groupby("act_symbol")["date"].diff().dt.days
            ev = ev[(ev["sep"].isna()) | (ev["sep"] > 20)]
            gaps_ev = ev["sep"].dropna()
            n_sym = daily["act_symbol"].nunique()
            anios = (daily["date"].max() - daily["date"].min()).days / 365.25
            earn = {"eventos": len(ev), "eventos_por_accion_anio": float(len(ev) / n_sym / anios),
                    "pct_separacion_70_110": float(100 * gaps_ev.between(70, 110).mean()),
                    "separacion_mediana": float(gaps_ev.median()),
                    "pct_cambios_diarios_bajo_umbral": float(100 * (daily_1d["d_log_iv"] < CRUSH).mean()),
                    "pct_caidas_con_rebote_al_dia_siguiente": pct_rebote}
            # estudio de evento, camino de log IV alrededor de la caida
            dd = daily[["act_symbol", "date", "log_iv"]].copy()
            dd["pos"] = dd.groupby("act_symbol").cumcount()
            evp = ev.merge(dd[["act_symbol", "date", "pos"]], on=["act_symbol", "date"])
            win = range(-15, 11)
            paths = []
            for k in win:
                t = evp.assign(pos=evp["pos"] + k).merge(dd, on=["act_symbol", "pos"], suffixes=("_ev", ""))
                ref = evp.assign(pos=evp["pos"] - 15).merge(dd, on=["act_symbol", "pos"], suffixes=("_ev", ""))
                m = t.merge(ref[["act_symbol", "date_ev", "log_iv"]].rename(columns={"log_iv": "ref"}),
                            on=["act_symbol", "date_ev"])
                paths.append((k, float(np.median(m["log_iv"] - m["ref"]))))
            paths = np.array(paths)
            earn["subida_pre_evento"] = float(paths[paths[:, 0] == -1, 1][0])
            earn["nivel_post_evento"] = float(paths[paths[:, 0] == 0, 1][0])
            print(earn)
            fig, axes = plt.subplots(1, 2, figsize=(13, 4))
            axes[0].plot(paths[:, 0], paths[:, 1] * 100, marker="o", ms=3, color="#b5442c")
            axes[0].axvline(0, color="black", lw=0.8)
            axes[0].set_xlabel("dias habiles respecto de la caida")
            axes[0].set_ylabel("log IV menos log IV 15 dias antes (%)")
            axes[0].set_title(f"Camino de la IV alrededor de caidas mayores a {-CRUSH:.0%}")
            axes[1].hist(gaps_ev.clip(0, 400), bins=80, color="#3b6ea5")
            for x in [91, 182, 273]:
                axes[1].axvline(x, color="grey", ls="--", lw=0.8)
            axes[1].set_xlabel("dias corridos entre caidas de una misma accion")
            axes[1].set_ylabel("eventos")
            axes[1].set_title(f"Separacion entre caidas, {earn['pct_separacion_70_110']:.0f}% entre 70 y 110 dias")
            vc.savefig(fig, "din_reportes")

        with r.step("random_walk"):
            px = data.load_raw_external("prices")
            px = px[px["act_symbol"].isin(vc.sample_symbols())].sort_values(["act_symbol", "date"])
            px["date"] = px["date"].astype("datetime64[ms]")
            px["ret"] = px.groupby("act_symbol")["adj_close"].transform(lambda s: np.log(s).diff())
            px = px[px["ret"].abs() < 1]
            rows = []
            for name, frame, col in [("retorno", px, "ret"), ("cambio_log_iv", daily_1d, "d_log_iv")]:
                for s, g in frame.groupby("act_symbol"):
                    x = g[col].dropna().to_numpy(float)
                    if len(x) < MIN_OBS:
                        continue
                    q, p = vc.ljung_box(x, 10)
                    q2, p2 = vc.ljung_box(x ** 2, 10)
                    row = {"serie": name, "act_symbol": s, "n": len(x), "ac1": vc.acf(x, 1)[1], "lb_p": p,
                           "lb2_p": p2, "runs_z": vc.runs_test(x)["z"], "runs_p": vc.runs_test(x)["p"]}
                    for qq in (2, 5, 10):
                        vr = vc.variance_ratio(x, qq)
                        row[f"vr{qq}"] = vr["vr"]
                        row[f"vr{qq}_p"] = vr["p"]
                    rows.append(row)
            rw = pd.DataFrame(rows)
            rw_sum = rw.groupby("serie").agg(
                acciones=("act_symbol", "size"), ac1_mediana=("ac1", "median"),
                vr2_mediana=("vr2", "median"), vr5_mediana=("vr5", "median"), vr10_mediana=("vr10", "median"),
                pct_vr2_rechaza=("vr2_p", lambda p: float(100 * (p < 0.05).mean())),
                pct_vr10_rechaza=("vr10_p", lambda p: float(100 * (p < 0.05).mean())),
                pct_lb_rechaza=("lb_p", lambda p: float(100 * (p < 0.05).mean())),
                pct_lb_cuadrados_rechaza=("lb2_p", lambda p: float(100 * (p < 0.05).mean())),
                pct_runs_rechaza=("runs_p", lambda p: float(100 * (p < 0.05).mean())),
                runs_z_mediana=("runs_z", "median"))
            # con Holm por familia de acciones, para no contar falsos positivos
            for (serie, col) in [("retorno", "vr2_p"), ("cambio_log_iv", "vr2_p"), ("retorno", "lb_p"),
                                 ("cambio_log_iv", "lb_p")]:
                p = rw[rw["serie"] == serie][col].to_numpy()
                rw_sum.loc[serie, f"pct_{col}_holm"] = float(100 * (stats.holm(p) < 0.05).mean())
            vc.save_table(rw_sum.T, "din_random_walk")
            print(rw_sum.T.round(3).to_string())
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, s in zip(axes, ["retorno", "cambio_log_iv"]):
                g = rw[rw["serie"] == s]
                ax.boxplot([g["vr2"], g["vr5"], g["vr10"]], tick_labels=["q=2", "q=5", "q=10"], showfliers=False)
                ax.axhline(1, color="black", lw=0.8)
                ax.set_ylabel("ratio de varianzas")
                ax.set_title(f"Ratio de varianzas por accion, {s.replace('_', ' ')}")
            vc.savefig(fig, "din_random_walk")

        with r.step("predictibilidad"):
            # correlaciones de los cambios de IV de hoy con variables del dia anterior, parte diaria
            d = daily_1d[["act_symbol", "date", "d_log_iv", "log_iv", "log_hv", "iv_year_high", "iv_year_low"]].copy()
            d = d.merge(px[["act_symbol", "date", "ret"]], on=["act_symbol", "date"], how="left")
            fr = vc.rates()[["date", "vixcls"]].assign(d_log_vix=lambda x: np.log(x["vixcls"]).diff())
            d = d.merge(fr[["date", "d_log_vix"]], on="date", how="left")
            d = d.sort_values(["act_symbol", "date"])
            g = d.groupby("act_symbol")
            d["d_log_iv_lag1"] = g["d_log_iv"].shift()
            d["ret_lag1"] = g["ret"].shift()
            d["d_log_vix_lag1"] = g["d_log_vix"].shift()
            d["log_iv_hv_lag1"] = g["log_iv"].shift() - g["log_hv"].shift()
            rng_ = (d["iv_year_high"] - d["iv_year_low"]).where(lambda x: x > 0)
            d["pos_rango_anual_lag1"] = ((np.exp(d["log_iv"]) - d["iv_year_low"]) / rng_).groupby(d["act_symbol"]).shift()
            d["log_iv_desvio_media_lag1"] = (d["log_iv"] - g["log_iv"].transform(
                lambda s: s.rolling(60, min_periods=20).mean())).groupby(d["act_symbol"]).shift()
            preds = ["d_log_iv_lag1", "ret_lag1", "d_log_vix_lag1", "log_iv_hv_lag1", "pos_rango_anual_lag1",
                     "log_iv_desvio_media_lag1", "ret", "d_log_vix"]
            pr = {}
            for c in preds:
                s_ = d[["d_log_iv", c]].dropna()
                s_ = s_.sample(min(N_SPEARMAN, len(s_)), random_state=vc.SEED)
                pr[c] = stats.spearman_ci(s_[c], s_["d_log_iv"], n_boot=1000).to_dict()
            prt = pd.DataFrame({k: {"spearman": v["statistic"], "ic_bajo": v["ci_low"], "ic_alto": v["ci_high"],
                                    "n": v["n"]} for k, v in pr.items()}).T
            full = d.dropna(subset=preds[:6] + ["d_log_iv"])
            prt.loc["r2_lineal_6_rezagos", "spearman"] = vc.ols_r2(full[preds[:6]].to_numpy(float),
                                                                   full["d_log_iv"].to_numpy(float))
            vc.save_table(prt, "din_predictibilidad")
            print(prt.round(4).to_string())

        r.log_metrics(persistencia=pers, prima_vol=vrp_y.to_dict(), iv_vs_hv_futura=ex, estacionariedad=est,
                      dia_semana=wk.to_dict(), mes=mk.to_dict(), mes_consistencia_entre_anios=mes_consistencia,
                      reportes=earn, random_walk=rw_sum.to_dict(),
                      predictibilidad=pr)


if __name__ == "__main__":
    main()
