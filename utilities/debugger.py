"""Comprehensive live debugging and terminal logging utility for GPT entity linkers.

This module provides real-time monospaced terminal output for Jupyter Notebooks,
pipeline subtask color coding, thread-safe log streaming, relative timing
calculation ([Total:xx | Step:xx]), and formatted disk logging.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import html
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Union

try:
    import ipywidgets as widgets
    from IPython.display import HTML, clear_output, display
    IPYWIDGETS_AVAILABLE = True
except ImportError:
    IPYWIDGETS_AVAILABLE = False

logger = logging.getLogger(__name__)


class SubtaskColor(str, Enum):
    """Hex color definitions for pipeline subtasks within the black terminal."""

    GPT_EL_SETTINGS = "#FFFFFF"  # White
    LANG_DETECT = "#FFA726"      # Orange
    NER = "#FFEE58"              # Yellow
    CLUSTERING = "#26C6DA"       # Cyan
    API_MCP = "#F06292"          # Pink
    LLM_REASONING = "#81C784"    # Green
    ERROR_WARN = "#EF5350"       # Bright red
    SPARQL = "#CE93D8"           # Light purple
    RESULT = "#80CBC4"           # Bright teal

    TERMINAL_BG = "#0c0d10"      # Dark background for terminal


TERMINAL_BG: str = SubtaskColor.TERMINAL_BG.value



class EntityLinkerDebugger:
    """Thread-safe live debugging and disk logging manager for entity linkers."""

    def __init__(
        self,
        version_tag: str = "wikidata_mcp",
        debug_ui: bool = False,
        debug_to_log: bool = False,
        log_dir: Union[str, Path] = ".",
        console_echo: bool = False,
        max_buffer_lines: int = 250,
        ui_flush_interval: float = 0.25,
        max_ui_entry_chars: int = 1500,
    ):
        """Initialize the debugger with version identifier, UI display flags, and log directory."""
        self.version_tag = version_tag
        self.debug_ui = debug_ui
        self.debug_to_log = debug_to_log
        self.log_dir = Path(log_dir)
        self.console_echo = console_echo
        self.log_file_path: Optional[Path] = None
        self._log_file_handle = None
        self._lock = threading.Lock()

        # relative timing state.
        self._session_start_time: float = time.time()
        self._last_event_time: float = self._session_start_time

        # widget UI components and throttled buffer state.
        self._terminal_html: Optional[widgets.HTML] = None
        self._terminal_container: Optional[widgets.VBox] = None
        self._lbl_log_file: Optional[widgets.HTML] = None
        self._chk_autoscroll: Optional[widgets.Checkbox] = None
        self._max_buffer_lines: int = max(20, int(max_buffer_lines))
        self._ui_flush_interval: float = max(0.0, float(ui_flush_interval))
        self._max_ui_entry_chars: int = max(200, int(max_ui_entry_chars))
        self._lines_buffer: Deque[str] = deque(maxlen=self._max_buffer_lines)
        self._ui_dirty: bool = False
        self._last_ui_flush_time: float = 0.0
        self._flush_timer: Optional[threading.Timer] = None

        if IPYWIDGETS_AVAILABLE:
            self._build_terminal_widget()

    def _render_terminal_html(self, content_html: str, auto_scroll: bool = True) -> str:
        """Render terminal content wrapped in the styled black background container with auto-scroll trigger."""
        scroll_trigger = ""
        if auto_scroll and self._chk_autoscroll and self._chk_autoscroll.value:
            # use a hidden image with onload handler because browsers execute image onload even when inserted via innerHTML.
            # find the scrollable container (.gptel-terminal-wrap) and scroll it directly to the bottom.
            scroll_trigger = (
                "<img src=\"data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=\" "
                "style=\"display:none;\" "
                "onload=\"(function(el){"
                "try{"
                "var wrap = el.closest('.gptel-terminal-wrap') || document.querySelector('.gptel-terminal-wrap');"
                "if(wrap){ wrap.scrollTop = wrap.scrollHeight; }"
                "}catch(e){}"
                "})(this);\" "
                "onerror=\"(function(el){"
                "try{"
                "var wrap = el.closest('.gptel-terminal-wrap') || document.querySelector('.gptel-terminal-wrap');"
                "if(wrap){ wrap.scrollTop = wrap.scrollHeight; }"
                "}catch(e){}"
                "})(this);\" />"
            )
        return (
            f"<div id='gptel-terminal-box' style='background-color: {TERMINAL_BG}; "
            f"color: #abb2bf; font-family: Consolas, \"Fira Code\", Monaco, monospace; "
            f"min-height: 350px; padding: 10px 14px; box-sizing: border-box; width: 100%; border-radius: 4px;'>"
            f"{content_html}"
            f"<div id='gptel-terminal-anchor' style='height: 1px; width: 100%; overflow-anchor: auto;'></div>"
            f"</div>"
            f"{scroll_trigger}"
        )

    def _build_terminal_widget(self) -> None:
        """Construct the interactive black terminal window widget."""
        header_title = widgets.HTML(
            f"<style>"
            f".gptel-terminal-wrap {{ background-color: {TERMINAL_BG} !important; overflow-y: auto !important; overflow-anchor: auto !important; scroll-behavior: smooth !important; }}"
            f".gptel-terminal-wrap .widget-html, .gptel-terminal-wrap .widget-html-content {{ background-color: {TERMINAL_BG} !important; width: 100% !important; min-height: 100% !important; margin: 0 !important; padding: 0 !important; }}"
            f"#gptel-terminal-box {{ background-color: {TERMINAL_BG} !important; min-height: 350px !important; width: 100% !important; box-sizing: border-box !important; }}"
            f".gptel-terminal-container {{ background-color: #181a1f !important; }}"
            f"</style>"
            f"<div style='font-family: Consolas, monospace; font-size: 13px; font-weight: bold; color: #61afef; display: flex; align-items: center;'>"
            f"<span style='background: #282c34; border-radius: 4px; padding: 2px 8px; margin-right: 8px;'>TERMINAL</span>"
            f"<span>GPT Entity Linker {self.version_tag} Live Debug Console</span>"
            f"</div>"
        )

        self._lbl_log_file = widgets.HTML(
            value="<span style='color: #7f848e; font-size: 11px; font-family: monospace;'>Log file: not started</span>",
            layout=widgets.Layout(margin="0 15px 0 0"),
        )

        btn_clear = widgets.Button(
            description="Clear terminal",
            button_style="warning",
            icon="trash",
            layout=widgets.Layout(width="130px", height="28px"),
        )
        btn_clear.on_click(self._on_clear_terminal)

        self._chk_autoscroll = widgets.Checkbox(
            value=True,
            description="Auto-scroll",
            indent=False,
            layout=widgets.Layout(width="110px"),
        )

        def on_autoscroll_toggle(change):
            if change.get("new"):
                with self._lock:
                    if self._terminal_html and self._lines_buffer:
                        self._terminal_html.value = self._render_terminal_html("".join(self._lines_buffer), auto_scroll=True)

        self._chk_autoscroll.observe(on_autoscroll_toggle, names="value")

        toolbar = widgets.HBox(
            [header_title, widgets.HBox([self._lbl_log_file, self._chk_autoscroll, btn_clear], layout=widgets.Layout(align_items="center"))],
            layout=widgets.Layout(justify_content="space-between", align_items="center", margin="0 0 6px 0"),
        )

        initial_msg = (
            "<div style='color: #5c6370; font-style: italic; font-family: Consolas, monospace;'>"
            "Terminal initialized. Start linking to view live subtask operations."
            "</div>"
        )
        self._terminal_html = widgets.HTML(
            value=self._render_terminal_html(initial_msg, auto_scroll=False),
            layout=widgets.Layout(width="100%"),
        )

        terminal_scroll_box = widgets.Box(
            [self._terminal_html],
            layout=widgets.Layout(
                width="100%",
                height="380px",
                overflow_y="auto",
                border="1px solid #282c34",
                border_radius="6px",
            ),
        )
        terminal_scroll_box.add_class("gptel-terminal-wrap")

        self._terminal_container = widgets.VBox(
            [toolbar, terminal_scroll_box],
            layout=widgets.Layout(
                width="100%",
                margin="10px 0 15px 0",
                padding="10px",
                border="1px solid #21252b",
                border_radius="8px",
                display="block" if self.debug_ui else "none",
            ),
        )
        self._terminal_container.add_class("gptel-terminal-container")

    def _cancel_flush_timer_locked(self) -> None:
        """Cancel any pending delayed UI flush timer while holding self._lock."""
        if self._flush_timer is not None:
            try:
                self._flush_timer.cancel()
            except Exception:
                pass
            self._flush_timer = None

    def _flush_ui_locked(self, now: Optional[float] = None) -> None:
        """Push buffered HTML lines to the notebook terminal widget while holding self._lock."""
        self._cancel_flush_timer_locked()
        self._ui_dirty = False
        if not (self.debug_ui and self._terminal_html):
            return
        self._last_ui_flush_time = time.time() if now is None else now
        self._terminal_html.value = self._render_terminal_html("".join(self._lines_buffer), auto_scroll=True)

    def _schedule_ui_flush_locked(self, now: float) -> None:
        """Flush immediately if the throttle interval elapsed, otherwise coalesce via a background timer."""
        if not (self.debug_ui and self._terminal_html):
            return
        elapsed = now - self._last_ui_flush_time
        if self._ui_flush_interval <= 0.0 or elapsed >= self._ui_flush_interval:
            self._flush_ui_locked(now)
            return
        self._ui_dirty = True
        if self._flush_timer is None:
            delay = max(0.01, self._ui_flush_interval - elapsed)
            timer = threading.Timer(delay, self.flush_ui)
            timer.daemon = True
            self._flush_timer = timer
            timer.start()

    def flush_ui(self) -> None:
        """Thread-safely flush any coalesced log entries to the live terminal widget."""
        with self._lock:
            self._flush_timer = None
            if self._ui_dirty and self.debug_ui and self._terminal_html:
                self._flush_ui_locked(time.time())

    def _on_clear_terminal(self, _):
        """Reset the terminal lines buffer and update display."""
        with self._lock:
            self._cancel_flush_timer_locked()
            self._lines_buffer.clear()
            self._ui_dirty = False
            if self._terminal_html:
                clear_msg = "<div style='color: #5c6370; font-style: italic; font-family: Consolas, monospace;'>Terminal cleared.</div>"
                self._terminal_html.value = self._render_terminal_html(clear_msg, auto_scroll=False)

    def set_debug_ui(self, enabled: bool) -> None:
        """Dynamically toggle the visibility of the black terminal widget."""
        self.debug_ui = enabled
        if self._terminal_container:
            self._terminal_container.layout.display = "block" if enabled else "none"
        if enabled:
            with self._lock:
                if self._lines_buffer and self._terminal_html:
                    self._flush_ui_locked(time.time())

    def set_debug_to_log(self, enabled: bool) -> None:
        """Dynamically toggle file logging on the fly."""
        self.debug_to_log = enabled

    def start_session(self, config: Dict[str, Any], session_name: str = "interactive_linking") -> None:
        """Initialize session timers, generate timestamped log file, and print configuration banner."""
        with self._lock:
            now = datetime.now()
            self._session_start_time = time.time()
            self._last_event_time = self._session_start_time
            self._cancel_flush_timer_locked()
            self._lines_buffer.clear()
            self._ui_dirty = False
            self._last_ui_flush_time = 0.0

            # create log file if disk logging is enabled.
            if self.debug_to_log:
                if self._log_file_handle:
                    try:
                        self._log_file_handle.close()
                    except Exception:
                        pass
                dt_str = now.strftime("%Y%m%d_%H%M%S")
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self.log_file_path = self.log_dir / f"log-{self.version_tag}_{dt_str}.txt"
                try:
                    self._log_file_handle = open(self.log_file_path, "w", encoding="utf-8")
                    if self._lbl_log_file:
                        self._lbl_log_file.value = (
                            f"<span style='color: #98c379; font-size: 11px; font-family: monospace;'>"
                            f"Log: <code>{self.log_file_path.name}</code>"
                            f"</span>"
                        )
                except Exception as err:
                    logger.warning(f"Could not open debug log file at {self.log_file_path}: {err}")
                    self._log_file_handle = None
            else:
                if self._lbl_log_file:
                    self._lbl_log_file.value = (
                        "<span style='color: #7f848e; font-size: 11px; font-family: monospace;'>"
                        "Log file: disabled"
                        "</span>"
                    )

        # write configuration header banner.
        self._emit_session_header(config, now)

    def _emit_session_header(self, config: Dict[str, Any], start_dt: datetime) -> None:
        """Write structured configuration header banner to terminal and log file."""
        lines = [
            "=" * 90,
            f"GPT ENTITY LINKER RUN LOG [{self.version_tag}]",
            f"Session started at: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 90,
            "ACTIVE PIPELINE CONFIGURATION:",
        ]
        for key, val in sorted(config.items()):
            # mask sensitive keys.
            if "key" in key.lower() or "token" in key.lower():
                display_val = "***hidden***" if val else "None"
            else:
                display_val = str(val)
            lines.append(f"  * {key:26s}: {display_val}")
        lines.append("=" * 90)

        header_text = "\n".join(lines)

        with self._lock:
            if self._log_file_handle:
                self._log_file_handle.write(header_text + "\n\n")
                self._log_file_handle.flush()

            if self.debug_ui and self._terminal_html:
                escaped = html.escape(header_text)
                colored_block = (
                    f"<pre style='color: {SubtaskColor.GPT_EL_SETTINGS.value}; font-family: Consolas, monospace; "
                    f"font-size: 11px; margin: 4px 0 10px 0; line-height: 1.3;'>{escaped}</pre>"
                )
                self._lines_buffer.append(colored_block)
                self._flush_ui_locked(time.time())

    @staticmethod
    def _format_details_block(details: Optional[Any]) -> str:
        """Serialize optional log details into a printable string block."""
        if details is None:
            return ""
        if isinstance(details, (dict, list)):
            try:
                details_str = json.dumps(details, indent=2, ensure_ascii=False)
            except Exception:
                details_str = str(details)
            return "\n" + details_str
        return f"\n{details}"

    def log(
        self,
        category: SubtaskColor,
        prefix: str,
        message: str,
        details: Optional[Any] = None,
        ui_details: Optional[Any] = None,
    ) -> None:
        """Thread-safe logging of a formatted event to UI terminal and disk."""
        now = time.time()
        with self._lock:
            total_sec = max(0.0, now - self._session_start_time)
            step_sec = max(0.0, now - self._last_event_time)
            self._last_event_time = now

            timing_tag = f"[Total:{total_sec:.1f}s | Step:{step_sec:.1f}s]"
            base_line = f"{timing_tag} [{prefix}] {message}"
            need_full_line = bool(self._log_file_handle or getattr(self, "console_echo", False))
            full_log_line = base_line + self._format_details_block(details) if need_full_line else ""

            # 1. disk file logging (always receives full details).
            if self._log_file_handle:
                try:
                    self._log_file_handle.write(full_log_line + "\n")
                    self._log_file_handle.flush()
                except Exception as err:
                    logger.debug(f"Error writing to debug log file: {err}")

            # 2. UI terminal output (compact, bounded, and throttled to avoid O(N^2) DOM/comm stalls).
            if self.debug_ui and self._terminal_html:
                effective_ui_details = details if ui_details is None else ui_details
                ui_log_line = base_line + self._format_details_block(effective_ui_details)
                if len(ui_log_line) > self._max_ui_entry_chars:
                    ui_log_line = (
                        ui_log_line[: self._max_ui_entry_chars]
                        + "\n... [truncated in live UI; see log file for full details]"
                    )
                escaped_text = html.escape(ui_log_line)
                line_html = (
                    f"<div style='color: {category.value}; font-family: Consolas, \"Fira Code\", Monaco, monospace; "
                    f"font-size: 11.5px; line-height: 1.4; margin: 2px 0; white-space: pre-wrap; word-break: break-word;'>"
                    f"{escaped_text}"
                    f"</div>"
                )
                self._lines_buffer.append(line_html)
                self._schedule_ui_flush_locked(now)

            # 3. optional console echo for standalone CLI test scripts.
            if getattr(self, "console_echo", False):
                print(full_log_line)

    # convenience subtask methods with standardized category colors.
    def log_settings(self, message: str, details: Optional[Any] = None) -> None:
        """Log pipeline configuration and initialization settings in white."""
        self.log(SubtaskColor.GPT_EL_SETTINGS, "SETTINGS", message, details)

    def log_lang_detect(self, message: str, details: Optional[Any] = None) -> None:
        """Log language identification results and confidence in orange."""
        self.log(SubtaskColor.LANG_DETECT, "LANG_DETECT", message, details)

    def log_ner(self, message: str, details: Optional[Any] = None) -> None:
        """Log named entity recognition engine selection and extracted spans in yellow."""
        self.log(SubtaskColor.NER, "NER", message, details)

    def log_clustering(self, message: str, details: Optional[Any] = None) -> None:
        """Log coreference mention clustering and canonical name selection in cyan."""
        self.log(SubtaskColor.CLUSTERING, "CLUSTERING", message, details)

    def log_mcp(
        self,
        direction: str,
        tool_name: str,
        args: Any,
        response: Any,
        from_cache: bool = False,
    ) -> None:
        """Log Model Context Protocol or Wikidata Action API tool requests and responses in pink."""
        cache_label = " [CACHE HIT]" if from_cache else " [LIVE NETWORK]"
        msg_header = f"{direction} {tool_name}{cache_label}"

        details_dict: Dict[str, Any] = {"arguments": args}
        ui_details_dict: Dict[str, Any] = {"arguments": args}
        if response is not None:
            if isinstance(response, list):
                # candidate list returned by search_items or mcp_retrieval.
                candidate_summaries: List[str] = []
                candidate_qids: List[str] = []
                for idx, it in enumerate(response, start=1):
                    if isinstance(it, dict):
                        qid = it.get("id") or it.get("qid") or "N/A"
                        label = it.get("label") or "No label"
                        desc = it.get("description") or it.get("desc") or "No description"
                        aliases = it.get("aliases") or []
                        al_str = f" (aliases: {', '.join(aliases[:4])})" if aliases else ""
                        candidate_summaries.append(f"[{idx}] {qid}: {label} — {desc}{al_str}")
                        if qid != "N/A":
                            candidate_qids.append(qid)
                    else:
                        candidate_summaries.append(f"[{idx}] {str(it)}")

                if candidate_qids:
                    msg_header = f"{direction} {tool_name}{cache_label} (found {len(candidate_qids)} candidates: {', '.join(candidate_qids[:6])}{'...' if len(candidate_qids) > 6 else ''})"
                else:
                    msg_header = f"{direction} {tool_name}{cache_label} (0 candidates found)"

                details_dict["candidates_found"] = len(candidate_qids)
                details_dict["candidates_expanded"] = candidate_summaries
                details_dict["raw_response"] = response
                # omit duplicate raw_response from the live HTML widget while keeping it in the disk log.
                ui_details_dict["candidates_found"] = len(candidate_qids)
                ui_details_dict["candidates_expanded"] = candidate_summaries[:10]

            elif isinstance(response, dict):
                # dictionary returned by get_item or similar.
                qid = response.get("id") or (args.get("item_id") if isinstance(args, dict) else "")
                label = response.get("label")
                desc = response.get("description")
                if qid and (label or desc):
                    msg_header = f"{direction} {tool_name}{cache_label} -> {qid} ({label or 'No label'}): {desc or 'No description'}"
                details_dict["response"] = response
                ui_summary: Dict[str, Any] = {}
                for key in ("id", "label", "description"):
                    if key in response and response[key]:
                        ui_summary[key] = response[key]
                if response.get("aliases"):
                    ui_summary["aliases"] = response["aliases"][:5]
                if response.get("claims"):
                    ui_summary["claims"] = response["claims"]
                ui_details_dict["response"] = ui_summary or response
            else:
                summary_str = str(response)
                details_dict["response_summary"] = summary_str
                ui_details_dict["response_summary"] = summary_str[:500]

        self.log(SubtaskColor.API_MCP, "API_MCP", msg_header, details_dict, ui_details=ui_details_dict)

    def log_llm(self, model_name: str, message: str, details: Optional[Any] = None) -> None:
        """Log language model prompting and disambiguation reasoning in green."""
        self.log(SubtaskColor.LLM_REASONING, "LLM", f"[{model_name}] {message}", details)

    def log_error(self, message: str, err: Optional[Exception] = None) -> None:
        """Log errors, exceptions, or fallbacks in bright red."""
        err_details = str(err) if err else None
        self.log(SubtaskColor.ERROR_WARN, "ERROR", message, err_details)

    def log_sparql(self, query: str, bindings_summary: Any) -> None:
        """Log SPARQL graph verification queries and binding results in purple."""
        details_obj = {"query": query, "bindings": bindings_summary}
        self.log(SubtaskColor.SPARQL, "SPARQL", "SPARQL relation verification query executed", details_obj)

    def log_result(self, message: str, details: Optional[Any] = None) -> None:
        """Log final document resolution milestones and summary results in bright teal."""
        self.log(SubtaskColor.RESULT, "RESULT", message, details)

    def close_session(self) -> None:
        """Flush pending UI output and close active disk log handles."""
        with self._lock:
            if self._ui_dirty and self.debug_ui and self._terminal_html:
                self._flush_ui_locked(time.time())
            else:
                self._cancel_flush_timer_locked()
            if self._log_file_handle:
                try:
                    self._log_file_handle.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Session closed.\n")
                    self._log_file_handle.flush()
                    self._log_file_handle.close()
                except Exception:
                    pass
                self._log_file_handle = None

    def get_widget(self) -> Optional[widgets.VBox]:
        """Return the root terminal widget container for notebook embedding."""
        return self._terminal_container


# alias for backwards compatibility.
DebuggerSession = EntityLinkerDebugger
