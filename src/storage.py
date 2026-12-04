"""Kullanıcı/Admin kimlik doğrulama ve yemek geçmişi SQLite depolama katmanı."""

from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
import sqlite3
import uuid

from PIL import Image, ImageOps
from werkzeug.security import check_password_hash, generate_password_hash


class AppStorage:
    """Kullanıcı hesaplarını, günlük hedefleri ve fotoğraflı öğün geçmişini yönetir."""

    def __init__(self, project_root: str | Path) -> None:
        self.root = Path(project_root)
        self.db_path = self.root / "data" / "app_data.db"
        self.history_img_dir = self.root / "static" / "history_images"
        self.food_img_dir = self.root / "static" / "food_images"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_img_dir.mkdir(parents=True, exist_ok=True)
        self.food_img_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    display_name TEXT NOT NULL,
                    daily_goal INTEGER NOT NULL DEFAULT 2000,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    summary_name TEXT NOT NULL,
                    total_kcal INTEGER NOT NULL,
                    total_grams REAL NOT NULL,
                    protein_g REAL NOT NULL,
                    carbs_g REAL NOT NULL,
                    fat_g REAL NOT NULL,
                    items_json TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    plate_mode TEXT NOT NULL DEFAULT 'auto',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            seeds = [
                ("kullanici", "123456", "user", "Demo Kullanıcı"),
                ("admin", "admin123", "admin", "Sistem Yöneticisi (Admin)"),
            ]
            for uname, pwd, role, dname in seeds:
                cur = conn.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
                if cur is None:
                    conn.execute(
                        "INSERT INTO users (username, password_hash, role, display_name, daily_goal, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (uname, generate_password_hash(pwd), role, dname, 2000, now),
                    )
            conn.commit()

    @staticmethod
    def _row_to_user(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "role": row["role"],
            "display_name": row["display_name"],
            "daily_goal": int(row["daily_goal"]),
        }

    def authenticate_user(self, username: str, password: str) -> dict | None:
        uname = (username or "").strip().lower()
        if not uname or not password:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE lower(username) = ?", (uname,)).fetchone()
            if row and check_password_hash(row["password_hash"], password):
                return self._row_to_user(row)
        return None

    def register_user(self, username: str, password: str, display_name: str = "") -> dict:
        uname = (username or "").strip().lower()
        if len(uname) < 3:
            raise ValueError("Kullanıcı adı en az 3 karakter olmalıdır.")
        if len(password or "") < 4:
            raise ValueError("Şifre en az 4 karakter olmalıdır.")
        if uname == "admin":
            raise ValueError("Bu kullanıcı adı rezerve edilmiştir.")
        dname = (display_name or "").strip() or uname
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            exists = conn.execute("SELECT id FROM users WHERE lower(username) = ?", (uname,)).fetchone()
            if exists:
                raise ValueError("Bu kullanıcı adı zaten kayıtlı.")
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, display_name, daily_goal, created_at) VALUES (?, ?, 'user', ?, 2000, ?)",
                (uname, generate_password_hash(password), dname, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_user(row)

    def get_user_by_id(self, user_id: int | None) -> dict | None:
        if not user_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return self._row_to_user(row)

    def update_daily_goal(self, user_id: int, goal: int) -> int:
        clamped = max(800, min(6000, int(goal)))
        with self._connect() as conn:
            conn.execute("UPDATE users SET daily_goal = ? WHERE id = ?", (clamped, int(user_id)))
            conn.commit()
        return clamped

    def save_history_thumbnail(self, image_bytes: bytes | None) -> str:
        """Analiz edilen tabak görselini static/history_images altına küçülterek kaydeder."""
        if not image_bytes:
            return "/static/food_images/generic_meal.jpg"
        try:
            im = Image.open(io.BytesIO(image_bytes))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = ImageOps.fit(im, (480, 340), method=Image.Resampling.LANCZOS)
            fname = f"meal_{uuid.uuid4().hex[:12]}.jpg"
            im.save(self.history_img_dir / fname, "JPEG", quality=84, optimize=True)
            return f"/static/history_images/{fname}"
        except Exception:
            return "/static/food_images/generic_meal.jpg"

    def save_food_image(self, food_key: str, raw_bytes: bytes) -> str:
        """Admin tarafından yüklenen yemek fotoğrafını static/food_images/<key>.jpg olarak kaydeder."""
        im = Image.open(io.BytesIO(raw_bytes))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            if im.mode == "P":
                im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1] if "A" in im.mode else None)
            im = bg
        else:
            im = im.convert("RGB")
        im = ImageOps.fit(im, (520, 360), method=Image.Resampling.LANCZOS)
        dest = self.food_img_dir / f"{food_key}.jpg"
        im.save(dest, "JPEG", quality=88, optimize=True)
        return f"/static/food_images/{food_key}.jpg"

    def add_history_entry(
        self,
        user_id: int,
        summary_name: str,
        total_kcal: int,
        total_grams: float,
        protein_g: float,
        carbs_g: float,
        fat_g: float,
        items: list[dict],
        image_url: str,
        plate_mode: str = "auto",
    ) -> dict:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        compact_items = [
            {
                "food_key": it.get("food_key"),
                "display_name_tr": it.get("display_name_tr"),
                "estimated_grams": round(float(it.get("estimated_grams", 0)), 1),
                "estimated_kcal": int(it.get("estimated_kcal", 0)),
            }
            for it in (items or [])
        ]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO meal_history
                (user_id, summary_name, total_kcal, total_grams, protein_g, carbs_g, fat_g, items_json, image_url, plate_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(user_id),
                    summary_name or "Öğün",
                    int(round(total_kcal)),
                    round(float(total_grams), 1),
                    round(float(protein_g), 1),
                    round(float(carbs_g), 1),
                    round(float(fat_g), 1),
                    json.dumps(compact_items, ensure_ascii=False),
                    image_url,
                    plate_mode,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM meal_history WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_history(row)

    @staticmethod
    def _row_to_history(row: sqlite3.Row) -> dict:
        try:
            items = json.loads(row["items_json"])
        except Exception:
            items = []
        return {
            "id": int(row["id"]),
            "user_id": int(row["user_id"]),
            "summary_name": row["summary_name"],
            "total_kcal": int(row["total_kcal"]),
            "total_grams": float(row["total_grams"]),
            "protein_g": float(row["protein_g"]),
            "carbs_g": float(row["carbs_g"]),
            "fat_g": float(row["fat_g"]),
            "items": items,
            "image_url": row["image_url"],
            "plate_mode": row["plate_mode"],
            "created_at": row["created_at"],
        }

    def list_history(self, user_id: int, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meal_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (int(user_id), int(limit)),
            ).fetchall()
            return [self._row_to_history(r) for r in rows]

    def delete_history_entry(self, entry_id: int, user_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM meal_history WHERE id = ? AND user_id = ?",
                (int(entry_id), int(user_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def clear_history(self, user_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM meal_history WHERE user_id = ?", (int(user_id),))
            conn.commit()

    def get_admin_overview(self) -> dict:
        with self._connect() as conn:
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            history_count = conn.execute("SELECT COUNT(*) FROM meal_history").fetchone()[0]
            recent_logs = conn.execute(
                """
                SELECT m.id, u.username, m.summary_name, m.total_kcal, m.plate_mode, m.created_at, m.image_url
                FROM meal_history m
                JOIN users u ON u.id = m.user_id
                ORDER BY m.id DESC LIMIT 20
                """
            ).fetchall()
        food_img_count = len(list(self.food_img_dir.glob("*.jpg")))
        return {
            "user_count": int(user_count),
            "history_count": int(history_count),
            "food_img_count": int(food_img_count),
            "recent_logs": [dict(r) for r in recent_logs],
        }
