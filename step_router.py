"""Step-level intent classification for ACTION , INFO(FACT_LOOKUP)."""
import re

action_patterns = re.compile(r"准备|切|加入|翻炒|搅拌|烤|煮|焯|腌|调味|装盘|炸|蒸|炖")
info_patterns = re.compile(r"介绍|风味|特点|推荐|哪些|什么|含义|来源|历史")

def classify_step(step:str)->str:
    if action_patterns.search(step):
        return "ACTION"
    return "INFO"