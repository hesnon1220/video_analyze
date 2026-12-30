from __future__ import annotations

import re

_PATHISH = re.compile(r"(?:[A-Za-z]:[\\/]|/|\\)")

_UPLOAD_RULES: tuple[tuple[str, str], ...] = (
    ("file is too small", "有檔案太小，可能沒選到完整影片，或上傳中斷。"),
    ("file is empty", "有檔案是空的，請重新選擇完整素材。"),
    ("exceeds upload size limit", "有檔案超過單檔上傳上限。"),
    ("has no video stream", "其中一個影片檔沒有影像軌。"),
    ("has no audio stream", "音樂檔沒有聲音軌。"),
    ("duration is invalid", "素材長度無效，請換一支可正常播放的檔案。"),
    ("could not be verified", "素材格式無法確認，請改用 mp4、mkv、wav 或 mp3。"),
    ("does not match declared type", "檔案內容和副檔名不一致。"),
    ("unsupported", "檔案類型不在允許清單內。"),
    ("binary data", "歌詞檔含有無法讀取的內容。"),
)

_JOB_RULES: tuple[tuple[str, str], ...] = (
    ("no story scenes", "去掉片頭片尾或過場後，沒有可用的劇情鏡頭。"),
    ("not a video file", "其中一部素材沒有可用的影像。"),
    ("ffmpeg", "影片讀取或轉檔失敗，請確認素材可以正常播放。"),
    ("ffprobe", "無法讀取素材資訊，請確認檔案完整。"),
    ("no audio", "音樂無法分析，請換一支有聲音的檔案。"),
    ("duration is invalid", "素材長度無效，無法排出成片。"),
    ("interpreter shutdown", "後端重新啟動時工作被中斷，恢復後會繼續處理。"),
    ("cannot schedule new futures", "後端重新啟動時工作被中斷，恢復後會繼續處理。"),
    ("not enough disk space", "輸出磁碟剩餘空間不足 40 GB，請先清掉舊的渲染中間檔。"),
)


def public_upload_error(raw: str) -> str:
    original = (raw or "").strip()
    if any("\u4e00" <= char <= "\u9fff" for char in original):
        return original
    text = original.lower()
    for needle, message in _UPLOAD_RULES:
        if needle in text:
            return message
    return "上傳檔案未通過檢查。"


def public_job_error(exc: BaseException) -> str:
    text = str(exc or "").strip()
    lowered = text.lower()
    from auto_amv.core.machine import ResourceStop

    if isinstance(exc, ResourceStop):
        return text
    from auto_amv.pipeline.project_edit import EditConflict

    if isinstance(exc, EditConflict) and exc.conflicts and not _PATHISH.search(text):
        return text
    for needle, message in _JOB_RULES:
        if needle in lowered:
            return message
    if text and not _PATHISH.search(text) and len(text) <= 160:
        return f"剪輯失敗：{text}"
    return "剪輯失敗。請檢查素材格式與長度後重試。"
