"""관심목록 온라인 저장 (Supabase: 이메일 로그인 + 사용자별 저장).

Streamlit 앱 설정 → Secrets 에 아래 두 줄이 있으면 켜진다. 없으면 이 기기에만 저장.
    SUPABASE_URL = "https://xxxx.supabase.co"
    SUPABASE_KEY = "sb_publishable_... (또는 anon public 키)"

데이터는 watchlists 테이블에 사용자당 한 줄(JSON)로 저장되고, 행 수준 보안(RLS)으로
로그인한 본인만 읽고 쓸 수 있다. 테이블 만드는 SQL은 SETUP_SQL 참고.
"""
from __future__ import annotations

import time

import requests

SETUP_SQL = """
create table if not exists public.watchlists (
  user_id uuid primary key default auth.uid() references auth.users(id) on delete cascade,
  data jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);
alter table public.watchlists enable row level security;
create policy "read own" on public.watchlists for select to authenticated using (auth.uid() = user_id);
create policy "insert own" on public.watchlists for insert to authenticated with check (auth.uid() = user_id);
create policy "update own" on public.watchlists for update to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
grant select, insert, update on public.watchlists to authenticated;
"""


class CloudError(Exception):
    pass


MSG = {
    "invalid_credentials": "이메일이나 비밀번호가 맞지 않아요.",
    "invalid login credentials": "이메일이나 비밀번호가 맞지 않아요.",
    "email_not_confirmed": "메일함에서 인증 링크를 먼저 눌러 주세요.",
    "email not confirmed": "메일함에서 인증 링크를 먼저 눌러 주세요.",
    "user_already_exists": "이미 가입된 이메일이에요. 로그인해 주세요.",
    "user already registered": "이미 가입된 이메일이에요. 로그인해 주세요.",
    "weak_password": "비밀번호가 너무 짧거나 쉬워요 (6자 이상).",
    "over_email_send_rate_limit": "인증 메일을 너무 자주 보냈어요. 잠시 뒤 다시 해 주세요.",
    "validation_failed": "이메일 형식을 확인해 주세요.",
}


def _err(r: requests.Response) -> CloudError:
    try:
        j = r.json()
    except Exception:
        j = {}
    code = str(j.get("error_code") or j.get("code") or j.get("error") or "").lower()
    text = str(j.get("msg") or j.get("message") or j.get("error_description") or r.text[:120])
    for k, v in MSG.items():
        if k in code or k in text.lower():
            return CloudError(v)
    return CloudError(f"서버 오류 ({r.status_code}): {text}")


class Cloud:
    def __init__(self, url: str, key: str):
        self.url, self.key = url.rstrip("/"), key

    def _h(self, token: str | None = None) -> dict:
        h = {"apikey": self.key, "Content-Type": "application/json"}
        h["Authorization"] = f"Bearer {token or self.key}"
        return h

    @staticmethod
    def _session(j: dict) -> dict:
        user = j.get("user") or {}
        return {"access": j["access_token"], "refresh": j["refresh_token"], "email": user.get("email", ""),
                "uid": user.get("id", ""), "exp": time.time() + int(j.get("expires_in", 3600)) - 60}

    # ---- 로그인
    def sign_up(self, email: str, password: str) -> dict | None:
        """가입. 이메일 인증이 꺼져 있으면 바로 로그인된 세션, 켜져 있으면 None(메일 확인 필요)."""
        r = requests.post(f"{self.url}/auth/v1/signup", json={"email": email, "password": password},
                          headers=self._h(), timeout=15)
        if r.status_code >= 400:
            raise _err(r)
        j = r.json()
        if j.get("access_token"):
            return self._session(j)
        if isinstance(j.get("identities"), list) and not j["identities"]:
            raise CloudError(MSG["user_already_exists"])
        return None

    def sign_in(self, email: str, password: str) -> dict:
        r = requests.post(f"{self.url}/auth/v1/token?grant_type=password",
                          json={"email": email, "password": password}, headers=self._h(), timeout=15)
        if r.status_code >= 400:
            raise _err(r)
        return self._session(r.json())

    def refresh(self, refresh_token: str) -> dict:
        r = requests.post(f"{self.url}/auth/v1/token?grant_type=refresh_token",
                          json={"refresh_token": refresh_token}, headers=self._h(), timeout=15)
        if r.status_code >= 400:
            raise _err(r)
        return self._session(r.json())

    def sign_out(self, access: str):
        try:
            requests.post(f"{self.url}/auth/v1/logout", headers=self._h(access), timeout=8)
        except Exception:
            pass

    # ---- 관심목록 읽기·쓰기 (본인 것만)
    def load(self, access: str) -> tuple[dict | None, str]:
        r = requests.get(f"{self.url}/rest/v1/watchlists?select=data,updated_at", headers=self._h(access), timeout=10)
        if r.status_code >= 400:
            raise _err(r)
        rows = r.json()
        if not rows:
            return None, ""
        return rows[0]["data"], rows[0]["updated_at"]

    def save(self, access: str, uid: str, data: dict) -> str:
        h = self._h(access) | {"Prefer": "resolution=merge-duplicates,return=representation"}
        body = {"user_id": uid, "data": data, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}
        r = requests.post(f"{self.url}/rest/v1/watchlists?on_conflict=user_id", json=body, headers=h, timeout=10)
        if r.status_code >= 400:
            raise _err(r)
        rows = r.json()
        return rows[0]["updated_at"] if rows else body["updated_at"]
