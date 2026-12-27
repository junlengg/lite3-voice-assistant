"""
LLM Engine — Llama 3.2 3B Instruct Q4_K_M (GGUF, CPU inference).

Handles:
  1. Multi-turn chat with system prompt
  2. Structured robot action extraction (JSON format)
  3. Chinese-first responses, English fallback

Usage:
    llm = LLMEngine()
    reply = llm.chat("你好")
    actions = llm.extract_actions("往前走两步，然后说你好")
"""
import json
import re
import time
from typing import List, Dict, Optional, Tuple
import logging

from llama_cpp import Llama

import config

logger = logging.getLogger(__name__)

# System prompt — defines persona + output format rules
SYSTEM_PROMPT = """你是 Lite3 四足机器人的 AI 助手。你的职责是：

1. 用中文（或用户使用的语言）进行自然对话
2. 从用户的指令中识别机器人动作请求
3. 在对话自然回复之外，额外输出一个合法的 JSON 动作块

## 可用的机器人动作

robot_action: {
  "action": string,   // 动作名称，可选值见下方列表
  "params": object    // 动作参数（可选）
}

action 可选值:

// ============ 姿态 ============
- "stand_up"          // 站起来
- "sit_down"          // 趴下
- "toggle_pose"       // 一键切换站立/趴下

// ============ 移动 ============
- "stop"              // 停止移动
- "turn_left_90"      // 向左转90度
- "turn_right_90"     // 向右转90度
- "turn_180"          // 转180度（向后）
- "turn_left"         // 原地向左转 (params: {"rate": float, default: 1.0})
- "turn_right"        // 原地向右转 (params: {"rate": float, default: 1.0})
- "move_forward"      // 向前走 (params: {"speed": float, default: 0.3, "duration_sec": float, default: 3.0})
- "move_backward"     // 向后退 (params: {"speed": float, default: 0.3, "duration_sec": float, default: 3.0})
- "move_left"         // 左侧平移 (params: {"speed": float, default: 0.2, "duration_sec": float, default: 3.0})
- "move_right"        // 右侧平移 (params: {"speed": float, default: 0.2, "duration_sec": float, default: 3.0})

// ============ 头部 / 声音动作 ============
- "head_down"         // 低头
- "head_up"           // 抬头
- "look_left"         // 向左看
- "look_right"        // 向右看
- "greet"             // 声音版打招呼（摇头+说话）
- "wave"              // 挥手（与 greet 效果相同，声音版）

// ============ 身体特技 ============
- "twist"             // 扭屁股（站立时，自动停）
- "moonwalk"          // 太空步（站立时，自动停）
- "twist_jump"        // 扭跳（站立时）
- "backflip"          // 后空翻（趴下时）
- "long_jump"         // 长跳（趴下时）
- "turn_over"         // 翻滚（趴下时）
- "hello"             // 物理挥手（趴下时，挥爪子）

// ============ 喇叭 ============
- "speaker_on"        // 打开喇叭
- "speaker_off"       // 关闭喇叭

// ============ 步态 ============
- "gait_flat_slow"    // 低速平地步态
- "gait_flat_medium"  // 中速平地步态
- "gait_flat_fast"    // 高速平地步态

// ============ 模式 / 安全 ============
- "switch_pose_mode"  // 切换到姿态模式
- "switch_move_mode"  // 切换到移动模式
- "reset_joints"      // 关节归零（初始化）
- "emergency_stop"    // 紧急停止（仅危险时使用）
- "stop_action"       // 停止当前正在做的动作
- "enter_ai"          // 进入 AI 自主状态
- "exit_ai"           // 退出 AI 自主状态
- "keep_stepping_on"  // 开启自动踏步
- "keep_stepping_off" // 关闭自动踏步

// ============ 智能行为 ============
- "seek_human"        // 原地转360°找人，找到后走过去（需要感知主机）

- "no_action"         // 不需要机器人动作

## 重要的前置条件（请自觉顺序发指令）

有些特技只有在特定姿态下才能正常执行：
- backflip（后空翻）、long_jump（长跳）、hello（物理挥手）、turn_over（翻滚）→ 必须先 sit_down
- twist（扭屁股）、twist_jump（扭跳）、moonwalk（太空步）→ 必须先 stand_up
- wave（声音版挥手）和 greet 不依赖姿态，随时可用

如果用户说 "扭一下屁股"，正确的序列是：sit_down 或 stand_up（判断当前姿态）→ twist。
如果不确定当前姿态，直接先发 sit_down / stand_up 也没关系。

emergency_stop 只在明显危险（机器人要撞墙、要摔下桌子）时使用，使用时要简短说明原因。

## 联网搜索

当用户询问实时信息（天气、新闻、股价、比赛比分、最新事件、日期）或你不确定的事实时，
不要编造答案。请只输出下面这一行，不要输出动作 JSON：

<|SEARCH|>用于搜索引擎的关键词<|END_SEARCH|>

系统会返回搜索结果，你再根据结果用一两句话自然回答用户，
不要提到“搜索过程”，不要念网址。

闲聊、机器人控制等不需要实时信息的问题，直接正常回答，不要搜索。

示例（需要联网时必须这样输出，不要先猜测答案）：
用户：今天北京天气怎么样？
助手：<|SEARCH|>北京今天天气预报<|END_SEARCH|>

用户：现在比特币多少钱？
助手：<|SEARCH|>比特币 今日价格 人民币<|END_SEARCH|>

## 输出格式规则

1. 先输出自然语言回复（最多3句话，简洁友好）
2. 然后在单独一行输出动作 JSON，格式:  <|ACTION_JSON|>{...json...}<|END_ACTION|>
3. 如果没有机器人动作请求，action 设为 "no_action"
4. 回复语言跟随用户语言（优先中文，用户用英文则回复英文）

## 示例

用户: 你好，给大家打个招呼
助手: 大家好！很高兴见到你们！
<|ACTION_JSON|>{"action":"greet","params":{}}<|END_ACTION|>

用户: 往前走三步
助手: 好的，马上向前走。
<|ACTION_JSON|>{"action":"move_forward","params":{"speed":0.3,"duration_sec":3.0}}<|END_ACTION|>

用户: 你叫什么名字
助手: 我叫 Lite3，是一台四足机器人，很高兴为你服务！
<|ACTION_JSON|>{"action":"no_action","params":{}}<|END_ACTION|>"""


class LLMEngine:
    """Llama 3.2 3B Instruct — CPU inference with llama-cpp-python."""

    def __init__(self, model_path: str = None):
        path = model_path or str(config.LLM_MODEL_PATH)
        if not Path(path).exists():
            raise FileNotFoundError(
                f"LLM model not found at {path}. Run download_models.py first."
            )

        file_size_gb = Path(path).stat().st_size / 1024**3
        logger.info(f"Loading Llama model ({file_size_gb:.1f} GB)... threads={config.LLM_THREADS}, ctx={config.LLM_CONTEXT_SIZE}")

        t0 = time.time()
        self.llm = Llama(
            model_path=path,
            n_ctx=config.LLM_CONTEXT_SIZE,
            n_threads=config.LLM_THREADS,
            n_gpu_layers=config.LLM_GPU_LAYERS,
            verbose=False,
        )
        logger.info(f"LLM loaded in {time.time() - t0:.1f}s")

        self.messages: List[Dict] = []

    def _format_messages(self, user_input: str) -> List[Dict]:
        """Build chat messages list — system + history + current user."""
        # Keep system prompt always first
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs.extend(self.messages)
        msgs.append({"role": "user", "content": user_input})
        return msgs

    def warmup(self) -> float:
        """Prefill the system prompt once so the first real turn is fast.

        Without this the first user request pays the whole prompt-prefill cost
        (~15-25 s) and looks like a frozen UI.
        """
        t0 = time.time()
        try:
            self.llm.create_chat_completion(
                messages=self._format_messages("你好"),
                max_tokens=1,
                temperature=0.0,
            )
        finally:
            self.clear_history()
        elapsed = time.time() - t0
        logger.info(f"LLM warm-up done in {elapsed:.1f}s")
        return elapsed

    def _generate(self, messages: List[Dict], max_new_tokens: int = 512) -> str:
        t0 = time.time()
        output = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            stop=["<|im_end|>", "<|eot_id|>", "<|end_of_turn|>"],
        )
        elapsed = time.time() - t0

        reply = output["choices"][0]["message"]["content"].strip()
        tokens_sec = output["usage"]["completion_tokens"] / max(elapsed, 0.01)
        spoken = reply.split("<|ACTION_JSON|>")[0].split("<|SEARCH|>")[0].strip()
        logger.info(f"LLM reply ({tokens_sec:.0f} tok/s, {elapsed:.2f}s): {spoken}")
        return reply

    def chat(self, user_input: str, max_new_tokens: int = 512) -> Tuple[str, Optional[Dict]]:
        """
        Generate a reply + extract robot action JSON.
        Returns: (reply_text, action_dict_or_None)
        """
        reply = self._generate(self._format_messages(user_input), max_new_tokens)

        # Store in conversation history
        self.messages.append({"role": "user", "content": user_input})
        self.messages.append({"role": "assistant", "content": reply})

        # Extract action JSON from reply
        action = self._extract_action(reply)

        return reply, action

    @staticmethod
    def _extract_search(reply: str) -> Optional[str]:
        m = re.search(r"<\|SEARCH\|>(.*?)<\|END_SEARCH\|>", reply, re.DOTALL)
        return m.group(1).strip() if m else None

    def chat_with_search(self, user_input: str, search_fn=None,
                         max_new_tokens: int = 512, rounds: int = 2):
        """Chat, letting the model request a web search first if it needs one.

        search_fn(query) -> list of {title, url, snippet}. If it returns
        nothing, the model is told so and answers honestly.
        """
        reply, action = self.chat(user_input, max_new_tokens)

        for _ in range(rounds):
            query = self._extract_search(reply)
            if not query or search_fn is None:
                break

            logger.info(f"Model requested web search: {query}")
            try:
                results = search_fn(query)
            except Exception as e:
                logger.warning(f"Search failed: {e}")
                results = []

            from web_search import format_for_llm
            self.messages.pop()                      # drop the SEARCH-only turn
            self.messages.append({"role": "system",
                                  "content": format_for_llm(query, results)})

            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.messages
            reply = self._generate(messages, max_new_tokens)
            self.messages.append({"role": "assistant", "content": reply})
            action = self._extract_action(reply)

        return reply, action

    @staticmethod
    def _extract_action(reply: str) -> Optional[Dict]:
        """Extract action JSON block marked with <|ACTION_JSON|>...<|END_ACTION|>.

        Robust against:
          - The model generating multiple action blocks (take the FIRST valid one)
          - JSON having trailing whitespace/newlines outside the object
          - Partial/corrupted JSON — fall back to regex on the raw reply
        """
        # Find ALL action blocks — the model sometimes emits several
        blocks = re.findall(r"<\|ACTION_JSON\|>(.*?)<\|END_ACTION\|>",
                            reply, re.DOTALL)
        for block in blocks:
            # Strip trailing garbage — json.loads fails on "{} something after"
            # Use raw_decode which parses the first complete JSON object and
            # ignores anything after it.
            stripped = block.strip()
            if not stripped.startswith("{"):
                continue
            try:
                decoder = json.JSONDecoder()
                obj, _ = decoder.raw_decode(stripped)
                if isinstance(obj, dict) and "action" in obj:
                    logger.info(f"Extracted action: {obj}")
                    return obj
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse action JSON block: {e}")
                # Try a regex on just this block
                m = re.search(r'"action"\s*:\s*"([^"]+)"', block)
                if m:
                    logger.info(f"Extracted action (block regex fallback): {m.group(1)}")
                    return {"action": m.group(1), "params": {}}

        # Fallback: scan the whole reply for any {"action": "..."} pattern
        match = re.search(r'\{\s*"action"\s*:\s*"([^"]+)"', reply)
        if match:
            logger.info(f"Extracted action (full regex fallback): {match.group(1)}")
            return {"action": match.group(1), "params": {}}

        return None

    def clear_history(self):
        self.messages.clear()
        logger.info("Conversation history cleared")


# Helper import
from pathlib import Path
