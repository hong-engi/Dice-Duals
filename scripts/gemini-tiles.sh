#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# 계정마다 Chrome 프로필과 디버깅 포트를 따로 쓴다. --account 1,2,3처럼 여러 계정을 함께 돌린다.
accounts=1
args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --account)
      accounts="${2:-}"
      shift
      [ "$#" -eq 0 ] || shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

if ! [[ "${accounts}" =~ ^[1-9](,[1-9])*$ ]]; then
  echo "--account에는 1~9 번호를 쉼표로 이어 적습니다 (예: 1,2,3)." >&2
  exit 1
fi

has_gemini_tab() {
  { curl -fsS "$1/json/list" 2>/dev/null || true; } | node -e '
    const fs = require("fs");
    const list = JSON.parse(fs.readFileSync(0, "utf8").trim() || "[]");
    const found = list.some(
      (t) => t.type === "page" && typeof t.url === "string" && t.url.startsWith("https://gemini.google.com")
    );
    process.exit(found ? 0 : 1);
  '
}

open_account() {
  local account="$1" cdp_url="$2"
  if ! curl -fsS "${cdp_url}/json/version" >/dev/null 2>&1; then
    npm run chrome:gemini --prefix tools/tile-images
    for _ in $(seq 1 30); do
      if curl -fsS "${cdp_url}/json/version" >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
  elif ! has_gemini_tab "${cdp_url}"; then
    curl -fsS -X PUT "${cdp_url}/json/new?https://gemini.google.com/app" >/dev/null
  fi

  # Gemini 탭이 없으면 일괄 실행이 첫 번째 열린 탭(ChatGPT일 수 있음)을 가로채므로 탭이 나타날 때까지 기다린다.
  # 로그인 전에는 accounts.google.com으로 넘어갈 수 있어 이때도 안내하고 멈춘다.
  for _ in $(seq 1 30); do
    if has_gemini_tab "${cdp_url}"; then
      return 0
    fi
    sleep 0.5
  done
  echo "계정 ${account}의 Gemini 탭을 찾지 못했습니다. 포트 ${GEMINI_PORT} Chrome에서 로그인과 Gemini 탭을 확인한 뒤 다시 실행하세요." >&2
  return 1
}

cdp_urls=""
for account in ${accounts//,/ }; do
  # 로그인된 Gemini 계정을 다시 쓰려고 Tourne-Sabre의 Chrome 프로필을 그대로 쓴다.
  profile=".gemini-profile-${account}"
  if [ "${account}" -eq 1 ]; then
    profile=.chatgpt-profile
  fi
  export GEMINI_PORT=$((9221 + account)) GEMINI_PROFILE="${profile}"
  export GEMINI_PROFILE_DIR="${TOURNE_DIR:-$HOME/git/Tourne-Sabre}/tools/effect-images/${profile}"
  cdp_url="http://127.0.0.1:${GEMINI_PORT}"
  open_account "${account}" "${cdp_url}"
  cdp_urls="${cdp_urls:+${cdp_urls},}${cdp_url}"
done

npm run gemini --prefix tools/tile-images -- --cdp "${cdp_urls}" --no-new-chat --update-manifest --timeout 300 --max-restarts 3 ${args[@]+"${args[@]}"}
