import requests
import datetime
import pandas as pd
import matplotlib.pyplot as plt


class CostModel:
    def __init__(self, mode: str = "electricity", zone: str = "DE-LU", gas_csv_path: str = None):
        """
        Initialisiert das CostModel für Strom oder Gas.

        Args:
            mode: "electricity" oder "gas"
            zone: Bidding zone für Strom (Standard "DE-LU")
            gas_csv_path: Pfad zur Gaspreis-CSV (nur für mode="gas")
        """
        self.mode = mode
        self.zone = zone
        self.df_prices = pd.DataFrame()
        self.gas_csv_path = gas_csv_path
        if self.mode == "gas":
            if not gas_csv_path:
                raise ValueError("Für Gas muss ein CSV-Pfad angegeben werden.")
            self._load_gas_prices()

    def _load_gas_prices(self):
        self.df_prices = pd.read_csv(self.gas_csv_path)
        self.df_prices["date"] = pd.to_datetime(self.df_prices["date"])
        self.df_prices = self.df_prices.sort_values("date").reset_index(drop=True)

    def fetch_prices(
        self,
        start_date,
        end_date,
        hub_name="TTF",
        country="Netherlands"
    ):
        """
        Lädt die Preise für den Zeitraum [start_date, end_date).
        Für Strom: Holt Daten aus API.
        Für Gas: Filtert CSV.
        """
        if self.mode == "electricity":
            start_str = start_date.strftime("%Y-%m-%d")
            end_str = end_date.strftime("%Y-%m-%d")
            url = f"https://api.energy-charts.info/price?bzn={self.zone}&start={start_str}&end={end_str}"
            response = requests.get(url)
            if response.status_code != 200:
                raise Exception(f"Fehler beim Abrufen der Daten: HTTP {response.status_code}")
            data = response.json()
            timestamps = data.get("unix_seconds", [])
            prices = data.get("price", [])
            if not timestamps or not prices:
                raise Exception("Keine Preisdaten im API-Ergebnis gefunden.")
            df = pd.DataFrame({
                "utc_time": pd.to_datetime(timestamps, unit="s", utc=True),
                "price_eur_per_mwh": prices,
            })
            df["local_time"] = df["utc_time"].dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
            self.df_prices = df[["local_time", "price_eur_per_mwh"]].sort_values("local_time").reset_index(drop=True)
        elif self.mode == "gas":
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            df_filtered = self.df_prices[
                (self.df_prices["hub_name"] == hub_name) &
                (self.df_prices["country"] == country) &
                (self.df_prices["date"] >= start) &
                (self.df_prices["date"] < end)
            ].sort_values("date").reset_index(drop=True)
            if df_filtered.empty:
                self.df_prices = pd.DataFrame(
                    columns=["date", "last_price", "hub_name", "country"]
                )
            else:
                self.df_prices = df_filtered[
                    ["date", "last_price", "hub_name", "country"]
                ].copy()
        else:
            raise ValueError("Unbekannter Modus: " + self.mode)

    def get_last_price_before(self, dt, hub_name="TTF", country="Netherlands"):
        """
        Gibt den letzten Preis zurück, dessen Zeitpunkt <= dt ist.
        Für Strom: dt ist naive lokale datetime.
        Für Gas: dt ist Datum oder datetime.
        """
        if self.df_prices.empty:
            raise Exception("Preisdaten sind nicht geladen. Bitte zuerst fetch_prices aufrufen.")

        if self.mode == "electricity":
            if dt.tzinfo is not None:
                raise ValueError("dt darf keine Zeitzone haben. Bitte naive lokale Zeit übergeben.")
            df_filtered = self.df_prices[self.df_prices["local_time"] <= dt]
            if df_filtered.empty:
                return None
            return df_filtered.iloc[-1]["price_eur_per_mwh"]
        elif self.mode == "gas":
            time = pd.to_datetime(dt).normalize()
            # After fetch_prices(), rows are already filtered to one hub; column hub_name may exist
            df = self.df_prices
            if "hub_name" in df.columns and "country" in df.columns:
                df_filtered = df[
                    (df["hub_name"] == hub_name) &
                    (df["country"] == country) &
                    (df["date"] <= time)
                ].sort_values("date", ascending=False)
            else:
                df_filtered = df[df["date"] <= time].sort_values("date", ascending=False)
            if df_filtered.empty:
                return None
            return float(df_filtered.iloc[0]["last_price"])
        else:
            raise ValueError("Unbekannter Modus: " + self.mode)

    def plot_prices(self, title: str = None, hub_name="TTF", country="Netherlands"):
        """
        Plottet die geladenen Preise.
        """
        if self.df_prices.empty:
            raise Exception("Preisdaten sind nicht geladen. Bitte zuerst fetch_prices aufrufen.")

        plt.figure(figsize=(12, 6))
        if self.mode == "electricity":
            plt.plot(self.df_prices["local_time"], self.df_prices["price_eur_per_mwh"], linestyle="-", color="tab:blue")
            plt.xlabel("Zeit")
            plt.ylabel("Preis (EUR/MWh)")
            plt.title(title or "Day-Ahead Strompreise")
        elif self.mode == "gas":
            plt.plot(self.df_prices["date"], self.df_prices["last_price"], linestyle="-", color="tab:orange")
            plt.xlabel("Datum")
            plt.ylabel("Gaspreis (EUR/MWh)")
            plt.title(title or f"Gaspreis für {hub_name}, {country}")
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()


# Beispiel-Nutzung:
if __name__ == "__main__":
    import datetime
    # Strom
    cm_elec = CostModel(mode="electricity", zone="DE-LU")
    start = datetime.date(2022, 1, 1)
    end = datetime.date(2022, 12, 31)
    cm_elec.fetch_prices(start, end)
    cm_elec.plot_prices()
    dt = datetime.datetime(2022, 1, 5, 12, 0)
    print("Letzter Strompreis:", cm_elec.get_last_price_before(dt))

    # Gas
    cm_gas = CostModel(mode="gas", gas_csv_path="2025_01_13_en_tsiny_haz_yevropeiski_khaby_spot.csv")
    cm_gas.fetch_prices("2022-01-01", "2022-12-31", hub_name="TTF")
    cm_gas.plot_prices()
    print("Letzter Gaspreis:", cm_gas.get_last_price_before("2022-08-12", hub_name="TTF"))

