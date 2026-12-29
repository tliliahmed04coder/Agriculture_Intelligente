from __future__ import annotations
import os, sqlite3
from typing import Any, Dict, List, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS mesures (site TEXT, ts INTEGER, temp_c REAL, hum_pct REAL, sol_pct REAL, PRIMARY KEY (site, ts));
CREATE TABLE IF NOT EXISTS comptages (site TEXT, ts INTEGER, vert INTEGER, tournant INTEGER, mur INTEGER, duree_ms REAL, PRIMARY KEY (site, ts));
CREATE TABLE IF NOT EXISTS detections (site TEXT, ts INTEGER, classe TEXT, cx REAL, cy REAL, rayon REAL);
CREATE TABLE IF NOT EXISTS alertes (id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT, ts INTEGER, type TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS anomalies (id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, genre TEXT, raison TEXT);
CREATE INDEX IF NOT EXISTS idx_alertes_site_ts ON alertes (site, ts);
"""


class Base:
    """Gestionnaire SQLite léger : création des tables, insertion anti-doublons et requêtes."""
    def __init__(self, chemin: str) -> None:
        self.cx = sqlite3.connect(chemin)
        self.cx.row_factory = sqlite3.Row
        self.cx.executescript(SCHEMA)
        self.cx.commit()

    def fermer(self) -> None:
        self.cx.close()

    def ajouter_mesure(self, site: str, ts: int, temp: Any, hum: Any, sol: Any) -> bool:
        c = self.cx.execute("INSERT OR IGNORE INTO mesures VALUES (?, ?, ?, ?, ?)", (site, ts, temp, hum, sol))
        self.cx.commit()
        return c.rowcount == 1

    def ajouter_comptage(self, site: str, ts: int, comptes: Dict[str, int], duree: float, fruits: Sequence[Dict]) -> bool:
        c = self.cx.execute("INSERT OR IGNORE INTO comptages VALUES (?, ?, ?, ?, ?, ?)", 
                            (site, ts, comptes["vert"], comptes["tournant"], comptes["mur"], duree))
        if c.rowcount == 1:
            self.cx.executemany("INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?)", 
                                [(site, ts, f["classe"], f["cx"], f["cy"], f["rayon"]) for f in fruits])
        self.cx.commit()
        return c.rowcount == 1

    def ajouter_alerte(self, site: str, ts: int, type_: str, message: str) -> None:
        self.cx.execute("INSERT INTO alertes (site, ts, type, message) VALUES (?, ?, ?, ?)", (site, ts, type_, message))
        self.cx.commit()

    def ajouter_anomalie(self, topic: str, genre: str, raison: str) -> None:
        self.cx.execute("INSERT INTO anomalies (topic, genre, raison) VALUES (?, ?, ?)", (topic, genre, raison))
        self.cx.commit()

    def lignes(self, requete: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.cx.execute(requete, params).fetchall()]

    def premiere(self, requete: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        res = self.lignes(requete, params)
        return res[0] if res else None


# ==========================================
# TEST AUTONOME
# ==========================================
if __name__ == "__main__":
    test_db = "test_base.sqlite"
    if os.path.exists(test_db): os.remove(test_db)
    
    db = Base(test_db)
    print("1ère insertion (attendu True)  :", db.ajouter_mesure("serre-01", 1000, 25.5, 60, 40))
    print("Doublon (attendu False)        :", db.ajouter_mesure("serre-01", 1000, 25.5, 60, 40))
    
    db.fermer()
    os.remove(test_db)