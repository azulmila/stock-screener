
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import io
import csv
import ssl
import time
import logging
import smtplib
import requests
import pandas as pd
import yfinance as yf

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from email.message import EmailMessage
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from concurrent.futures import ThreadPoolExecutor, as_completed


# =========================================================
# 配置
# =========================================================

BASE_DIR = "/root/stock-screener"
ENV_FILE = os.path.join(BASE_DIR, ".env")
LOG_FILE = os.path.join(BASE_DIR, "stock_screener.log")

MIN_MARKET_CAP = 10_000_000_000
TOP_N = 30
BATCH_SIZE = 80
PERIODS = [7, 14, 30]

NY = ZoneInfo("America/New_York")

os.makedirs(BASE_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)


def load_env(path):
    """读取简单的 KEY=VALUE 配置文件。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"配置文件不存在：{path}")

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def get_config(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"缺少配置项：{name}")
    return value


# =========================================================
# 获取美国上市股票及市值
# =========================================================

def parse_market_cap(value):
    """将市值字符串转换为美元数值。"""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip().replace(",", "").replace("$", "")

    try:
        return float(s)
    except ValueError:
        return None



def get_stock_universe():
    """
    分别获取 Nasdaq、NYSE、AMEX 股票列表。
    解析 Nasdaq API 的 data.table.rows 结构，并按代码去重。
    """
    url = "https://api.nasdaq.com/api/screener/stocks"

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/"
    }

    exchanges = ["nasdaq", "nyse", "amex"]
    stocks = {}

    with requests.Session() as session:
        for exchange in exchanges:
            params = {
                "tableonly": "true",
                "limit": "5000",
                "offset": "0",
                "exchange": exchange
            }

            response = session.get(
                url,
                params=params,
                headers=headers,
                timeout=30
            )
            response.raise_for_status()

            payload = response.json()
            data = payload.get("data") or {}
            table = data.get("table") or {}
            rows = table.get("rows") or data.get("rows") or []

            if not rows:
                raise RuntimeError(
                    f"{exchange} 股票列表为空，"
                    "停止扫描，避免生成不完整排行榜。"
                )

            logging.info(
                "%s 股票列表返回 %s 条，总记录数 %s",
                exchange,
                len(rows),
                data.get("totalrecords")
            )

            for row in rows:
                symbol = str(row.get("symbol") or "").strip().upper()
                name = str(row.get("name") or "").strip()

                if not symbol:
                    continue

                cap = parse_market_cap(row.get("marketCap"))

                if cap is None or cap <= MIN_MARKET_CAP:
                    continue

                lower_name = name.lower()
                excluded_words = [
                    " etf", " fund", " trust", " etn",
                    " warrant", " warrants",
                    " depositary receipt"
                ]

                if any(word in lower_name for word in excluded_words):
                    continue

                yahoo_symbol = symbol.replace(".", "-")

                # 同一股票可能出现在多个列表中，按代码去重。
                stocks[yahoo_symbol] = {
                    "symbol": yahoo_symbol,
                    "name": name or yahoo_symbol,
                    "market_cap": cap
                }

    if not stocks:
        raise RuntimeError(
            "没有找到市值严格超过100亿美元的候选股票。"
        )

    logging.info(
        "三个交易所去重后，市值超过100亿美元的候选股票：%s",
        len(stocks)
    )

    return stocks

# =========================================================
# 批量获取历史行情
# =========================================================

def download_batch(symbols, start_date, end_date):
    """下载一批股票日线；返回空表由调用方处理。"""
    for attempt in range(3):
        try:
            data = yf.download(
                tickers=symbols,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                actions=False,
                group_by="ticker",
                threads=True,
                progress=False,
                timeout=30,
                multi_level_index=True
            )

            if data is not None and not data.empty:
                return data

            logging.warning(
                "行情为空，批次 %s，重试 %s",
                symbols[:3], attempt + 1
            )

        except Exception as exc:
            logging.warning(
                "下载失败，重试 %s：%s",
                attempt + 1, exc
            )

        time.sleep(2 * (attempt + 1))

    return pd.DataFrame()


def extract_symbol_data(data, symbol, multi_symbol):
    """兼容 yfinance 多股票列结构。"""
    if data.empty:
        return pd.DataFrame()

    try:
        if isinstance(data.columns, pd.MultiIndex):
            level0 = data.columns.get_level_values(0)
            level1 = data.columns.get_level_values(1)

            if symbol in level0:
                result = data[symbol].copy()
            elif symbol in level1:
                result = data.xs(
                    symbol, axis=1, level=1
                ).copy()
            else:
                return pd.DataFrame()
        else:
            if multi_symbol:
                return pd.DataFrame()
            result = data.copy()

        required = {"Open", "Close"}

        if not required.issubset(set(result.columns)):
            return pd.DataFrame()

        result = result[["Open", "Close"]].dropna()
        result.index = pd.to_datetime(result.index)

        # 按日期排序，去掉重复交易日。
        result = result[~result.index.duplicated(keep="last")]
        result = result.sort_index()

        return result

    except Exception as exc:
        logging.warning("%s 行情解析失败：%s", symbol, exc)
        return pd.DataFrame()


# =========================================================
# 计算 7、14、30 天涨幅
# =========================================================

def calculate_returns(stocks, histories, today):
    results = {period: [] for period in PERIODS}
    today_naive = pd.Timestamp(today).normalize()

    for symbol, info in stocks.items():
        hist = histories.get(symbol)

        if hist is None or hist.empty:
            continue

        try:
            hist = hist.copy()
            idx = pd.to_datetime(hist.index)

            if idx.tz is not None:
                idx = idx.tz_convert(NY).tz_localize(None)

            hist.index = idx.normalize()
            hist = hist[~hist.index.duplicated(keep="last")]
            hist = hist.sort_index()

            # 必须有统计日当天的有效收盘价。
            if today_naive not in hist.index:
                logging.warning(
                    "%s 缺少统计日 %s 的行情，跳过。",
                    symbol, today
                )
                continue

            current_close = float(hist.loc[today_naive, "Close"])

            # 排除 NaN、无穷值和非正价格。
            if not pd.notna(current_close):
                continue
            if not __import__("math").isfinite(current_close):
                continue
            if current_close <= 0:
                continue

            for days in PERIODS:
                target_date = today_naive - pd.Timedelta(days=days)

                # 过去 N 个日历日内，第一个实际交易日；
                # 不包含统计日当天。
                candidates = hist[
                    (hist.index >= target_date) &
                    (hist.index < today_naive)
                ]

                if candidates.empty:
                    continue

                # 不跳过基准日去选择更晚日期，否则会改变统计口径。
                first_day = candidates.index[0]

                try:
                    opening_price = float(candidates.iloc[0]["Open"])
                except (TypeError, ValueError, KeyError):
                    continue

                if not pd.notna(opening_price):
                    continue
                if not __import__("math").isfinite(opening_price):
                    continue
                if opening_price <= 0:
                    continue

                change_pct = (
                    current_close / opening_price - 1
                ) * 100

                if not __import__("math").isfinite(change_pct):
                    continue

                results[days].append({
                    "period_days": days,
                    "symbol": symbol,
                    "name": info["name"],
                    "market_cap": info["market_cap"],
                    "start_date": first_day.strftime("%Y-%m-%d"),
                    "start_open": opening_price,
                    "end_date": today,
                    "end_close": current_close,
                    "change_pct": change_pct
                })

        except Exception as exc:
            logging.warning(
                "%s 涨幅计算失败，跳过：%s",
                symbol, exc
            )
            continue

    for days in PERIODS:
        results[days].sort(
            key=lambda x: x["change_pct"],
            reverse=True
        )
        results[days] = results[days][:TOP_N]

    return results


# =========================================================
# 生成报告及 CSV 附件
# =========================================================

def format_money(value):
    return f"${value:,.2f}"


def format_cap(value):
    return f"${value / 1_000_000_000:,.2f}B"


def build_report(results, today):
    sections = []

    for days in PERIODS:
        rows = results[days]

        sections.append(
            f"<h2>过去 {days} 天涨幅排行榜（前 {TOP_N} 名）</h2>"
        )

        if not rows:
            sections.append("<p>该周期没有可用的完整行情数据。</p>")
            continue

        sections.append("""
        <table border="1" cellpadding="5" cellspacing="0"
               style="border-collapse:collapse;font-size:12px">
        <tr>
          <th>排名</th><th>代码</th><th>公司</th>
          <th>市值</th><th>基准交易日</th>
          <th>基准开盘价</th><th>统计日收盘价</th><th>涨幅</th>
        </tr>
        """)

        for rank, row in enumerate(rows, 1):
            sections.append(
                "<tr>"
                f"<td>{rank}</td>"
                f"<td>{row['symbol']}</td>"
                f"<td>{row['name']}</td>"
                f"<td>{format_cap(row['market_cap'])}</td>"
                f"<td>{row['start_date']}</td>"
                f"<td>{format_money(row['start_open'])}</td>"
                f"<td>{format_money(row['end_close'])}</td>"
                f"<td><b>{row['change_pct']:.2f}%</b></td>"
                "</tr>"
            )

        sections.append("</table>")

    html = f"""
    <html>
    <body>
      <h1>美股阶段涨幅排行榜</h1>
      <p>统计日期：{today}</p>
      <p>市值筛选：严格大于 100 亿美元。</p>
      <p>涨幅 = 统计日收盘价 / 区间首个交易日开盘价 - 1。</p>
      <p>区间按自然日回溯，基准日为回溯区间内第一个实际交易日。</p>
      {''.join(sections)}
      <hr>
      <p>数据来源：Nasdaq 股票筛选接口及 Yahoo Finance。</p>
      <p>免费行情数据可能存在延迟、遗漏或接口错误，仅供参考。</p>
    </body>
    </html>
    """

    all_rows = []

    for days in PERIODS:
        for rank, row in enumerate(results[days], 1):
            item = dict(row)
            item["rank"] = rank
            all_rows.append(item)

    csv_buffer = io.StringIO()
    fieldnames = [
        "period_days", "rank", "symbol", "name",
        "market_cap", "start_date", "start_open",
        "end_date", "end_close", "change_pct"
    ]

    writer = csv.DictWriter(
        csv_buffer, fieldnames=fieldnames
    )
    writer.writeheader()
    writer.writerows(all_rows)

    # 对出现在两个或以上周期排行榜中的股票，在邮件 HTML 中加粗。
    symbol_periods = {}
    for period in PERIODS:
        for row in results[period]:
            symbol_periods.setdefault(row["symbol"], set()).add(period)

    repeated_symbols = {
        symbol
        for symbol, periods in symbol_periods.items()
        if len(periods) >= 2
    }

    for period in PERIODS:
        for row in results[period]:
            symbol = row["symbol"]
            name = row["name"]

            if symbol in repeated_symbols:
                for value in (symbol, name):
                    html = html.replace(
                        f">{value}<",
                        f"><strong>{value}</strong><"
                    )

    return html, csv_buffer.getvalue()


# =========================================================
# 发送邮件
# =========================================================

def send_email(subject, html, csv_text):
    host = get_config("SMTP_HOST")
    port = int(get_config("SMTP_PORT"))
    username = get_config("SMTP_USER")
    password = get_config("SMTP_PASSWORD")
    recipient = get_config("EMAIL_TO")

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = username
    msg["To"] = recipient

    alternative = MIMEMultipart("alternative")
    alternative.attach(
        MIMEText("美股涨幅排行榜请查看 HTML 邮件或 CSV 附件。", "plain", "utf-8")
    )
    alternative.attach(MIMEText(html, "html", "utf-8"))
    msg.attach(alternative)

    attachment = MIMEBase("text", "csv")
    attachment.set_payload(csv_text.encode("utf-8-sig"))
    encoders.encode_base64(attachment)
    attachment.add_header(
        "Content-Disposition",
        "attachment",
        filename="us_stock_returns.csv"
    )
    msg.attach(attachment)

    context = ssl.create_default_context()

    with smtplib.SMTP_SSL(
        host, port, context=context, timeout=30
    ) as server:
        server.login(username, password)
        server.send_message(msg)

    logging.info("报告邮件已发送至 %s", recipient)


# =========================================================
# 主程序
# =========================================================

def main():
    load_env(ENV_FILE)

    now_ny = datetime.now(NY)
    today = now_ny.date()
    today_str = today.isoformat()

    # 仅允许在美股正常收盘后执行。
    if now_ny.hour < 17:
        raise RuntimeError(
            f"纽约时间 {now_ny:%H:%M}，尚未到正常收盘时间。"
        )

    logging.info("开始扫描，纽约日期：%s", today_str)

    stocks = get_stock_universe()

    start_date = (today - timedelta(days=45)).isoformat()
    end_date = (today + timedelta(days=1)).isoformat()

    symbols = list(stocks.keys())
    histories = {}

    # 分批下载，避免单次请求过大。
    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i:i + BATCH_SIZE]

        logging.info(
            "下载行情：%s / %s",
            min(i + BATCH_SIZE, len(symbols)),
            len(symbols)
        )

        data = download_batch(batch, start_date, end_date)

        for symbol in batch:
            hist = extract_symbol_data(
                data, symbol, multi_symbol=len(batch) > 1
            )

            if not hist.empty:
                histories[symbol] = hist

        time.sleep(1)

    # 以 SPY 辅助确认当天是否为实际交易日及行情是否更新。
    spy = yf.Ticker("SPY").history(
        start=start_date,
        end=end_date,
        auto_adjust=False
    )

    if spy.empty:
        raise RuntimeError("无法获取 SPY 行情，停止发送。")

    spy_dates = pd.to_datetime(spy.index)

    if spy_dates.tz is not None:
        spy_dates = spy_dates.tz_convert(NY).tz_localize(None)

    spy_dates = spy_dates.normalize()

    if pd.Timestamp(today) not in spy_dates:
        logging.info(
            "%s 不是已确认有 SPY 日线数据的交易日，不发送邮件。",
            today_str
        )
        return

    results = calculate_returns(stocks, histories, today_str)

    if not any(results[days] for days in PERIODS):
        raise RuntimeError("所有周期都没有有效结果，停止发送。")

    # 确认行情覆盖率，避免数据源异常时发送不完整排行榜。
    available_ratio = len(histories) / max(len(stocks), 1)

    logging.info(
        "有效行情覆盖率：%.1f%% (%s/%s)",
        available_ratio * 100, len(histories), len(stocks)
    )

    if available_ratio < 0.50:
        raise RuntimeError(
            "有效行情覆盖率低于50%，可能存在接口限流，停止发送。"
        )

    html, csv_text = build_report(results, today_str)

    subject = f"美股涨幅排行榜 | {today_str}"

    send_email(subject, html, csv_text)

    logging.info("扫描完成。")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("程序运行失败")
        raise
