# Arma la tabla de features ex ante sobre la muestra de 4% (universo, vencimientos hasta 2025-06-30) para los insights 6 a 10
# Todo sale de la cotizacion anterior de la accion o de historia previa, cache en el temporal

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import ins_persistencia as ip  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd  # noqa: E402

from opciones import data, targets, tracking  # noqa: E402
from ins_calendario import dias_habiles  # noqa: E402

SUP = ["n_contratos", "frac_bid_cero", "spread_atm", "atm_iv", "skew", "curv", "pend_plazo"]


def superficie_prev() -> pd.DataFrame:
    s = sc.load_cache("superficie")
    s["date"] = s["date"].astype("datetime64[ns]")
    s = s.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    g = s.groupby("act_symbol")
    out = s[["act_symbol", "date"]].copy()
    for c in SUP:
        out[c + "_prev"] = g[c].shift(1)
    # skew extremo, contra el p90 de las 250 cotizaciones anteriores de la propia accion
    out["skew_p90_hist"] = g["skew"].transform(lambda v: v.shift(1).rolling(250, min_periods=60).quantile(0.9))
    out["skew_p10_hist"] = g["skew"].transform(lambda v: v.shift(1).rolling(250, min_periods=60).quantile(0.1))
    out["atm_media60"] = g["atm_iv"].transform(lambda v: v.shift(1).rolling(60, min_periods=20).mean())
    return out


def main():
    with tracking.run("eda_ins_features", params={"muestra": "4% semilla 42", "corte": str(ic.CORTE.date())}) as r:
        with r.step("muestra"):
            df = ic.muestra()
        with r.step("superficie"):
            sp = superficie_prev()
            df = df.merge(sp, on=["act_symbol", "date"], how="left")
        with r.step("historia"):
            h = sc.stock_history()
            m = sc.asof(df[["act_symbol", "date"]], h, by="act_symbol", cols=["log_dolar_vol", "frec_saltos", "ret_20"],
                        tol_days=10)
            for c in ("log_dolar_vol", "frec_saltos", "ret_20"):
                df[c] = m[c].to_numpy()
            v = sc.vix_table()
            m = sc.asof(df[["date"]], v, cols=["log_vix", "pend_vix"])
            df["log_vix"] = m["log_vix"].to_numpy()
            df["pend_vix"] = m["pend_vix"].to_numpy()
        with r.step("calendario"):
            cal = targets.trading_calendar(data.load_raw_external("prices")[["date"]])
            df["hab"] = dias_habiles(cal, df["date"], df["expiration"])
            df["frac_nh"] = 1 - df["hab"] / df["dte"]
        with r.step("paridad"):
            P = ic.load_cache("paridad")
            P["date"] = P["date"].astype("datetime64[ns]")
            P["expiration"] = P["expiration"].astype("datetime64[ns]")
            P = P.sort_values(["act_symbol", "expiration", "date"])
            P["paridad_prev"] = P.groupby(["act_symbol", "expiration"])["dif_rel"].shift(1)
            df = df.merge(P[["act_symbol", "date", "expiration", "paridad_prev"]], on=["act_symbol", "date", "expiration"],
                          how="left")
        with r.step("persistencia"):
            C = ic.load_cache("celdas")
            C["date"] = C["date"].astype("datetime64[ns]")
            C["expiration"] = C["expiration"].astype("datetime64[ns]")
            C = C[C["expiration"] <= ic.CORTE]
            E = C.groupby(["act_symbol", "expiration"])[ip.SUMAS].sum().reset_index()
            G = C.assign(_t="todo").groupby(["_t", "expiration"])[ip.SUMAS].sum().reset_index()
            y_tip, yotm_tip = E["y"].median(), E["y_otm"].median()
            del C
            Q = df[["act_symbol", "date"]].drop_duplicates().reset_index(drop=True)
            hq = ip.rolling_by_group(E, "act_symbol", Q, 365)
            gq = ip.rolling_by_group(G, "_t", Q.assign(_t="todo"), 365)
            enc = ip.encode(hq, gq, 3 * y_tip, 3 * yotm_tip)
            Q["enc_mid_12m"] = enc["enc_mid"]
            Q["enc_otm_12m"] = enc["enc_otm"]
            Q["enc_bs_12m"] = enc["enc_bs"]
            df = df.merge(Q, on=["act_symbol", "date"], how="left")
        with r.step("derivadas"):
            df["log_hv"] = np.log(df["hv"])
            df["log_iv_hv_prev"] = np.log(df["iv_prev"] / df["hv"])
            df["log_atm_prev"] = np.log(df["atm_iv_prev"])
            df["log_atm_hv_prev"] = np.log(df["atm_iv_prev"] / df["hv"])
            df["pos_sonrisa_prev"] = np.log(df["iv_prev"] / df["atm_iv_prev"])
            df["atm_vs_media60"] = np.log(df["atm_iv_prev"] / df["atm_media60"])
            df["raiz_T"] = np.sqrt(df["T"])
            df["log_n_contratos_prev"] = np.log(df["n_contratos_prev"])
            df["invertida"] = (df["pend_plazo_prev"] < 0).astype(float).where(df["pend_plazo_prev"].notna())
            df["skew_extremo"] = (df["skew_prev"] > df["skew_p90_hist"]).astype(float).where(df["skew_p90_hist"].notna())
            df["skew_bajo"] = (df["skew_prev"] < df["skew_p10_hist"]).astype(float).where(df["skew_p10_hist"].notna())
            df["reporte_esperado"] = df["reporte_esperado"].astype(float)
            df["res_m"] = df["y"] - df["p_mid"]
            df["res_bs"] = df["y"] - df["p_bs_hv"]
            df.to_parquet(ic.cache_path("feat_muestra"), index=False)
        r.log_data(filas=len(df), columnas=list(df.columns), fingerprint=tracking.fingerprint(df[["y", "p_mid"]]))
        print(len(df), df[["log_iv_hv_prev", "skew_extremo", "invertida", "paridad_prev", "enc_otm_12m", "frac_nh"]]
              .notna().mean().round(3).to_dict())


if __name__ == "__main__":
    main()
