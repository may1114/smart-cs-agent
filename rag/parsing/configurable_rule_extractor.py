import re


class ConfigurableRuleExtractor:
    """
    可配置化规则抽取器
    新增格式只需扩展 PATTERNS 配置，无需修改主逻辑
    """

    # ========== 可配置：所有抽取模板，按优先级排序 ==========
    # 命名分组对应字段，新增格式只需要往列表里加正则
    PATTERNS = [
        # 模式1：完整格式：名称：功效 规格 价格 厂家
        {
            "name": "full_mode_1",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>.+?)\s+(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+?)$",
            "fields": ["product_name", "indication", "spec", "price", "manufacturer"],
        },
        # 模式2：名称：价格 厂家（短格式，无功效无规格）
        {
            "name": "short_mode_1",
            "pattern": r"^(?P<product_name>.+?)：(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+?)$",
            "fields": ["product_name", "price", "manufacturer"],
        },
        # 模式3：名称：功效 规格 价格（无厂家）
        {
            "name": "no_manufacturer_mode",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>.+?)\s+(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))$",
            "fields": ["product_name", "indication", "spec", "price"],
        },
        # 模式4：多行折行格式（长功效描述换行）
        {
            "name": "multi_line_mode",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>[\s\S]+?)\s+(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+)$",
            "fields": ["product_name", "indication", "spec", "price", "manufacturer"],
        },
        # 模式5：【名称】 价格 （短格式，无功效无规格,厂家）
        {
            "name": "bracket_simple",
            "pattern": r"^【(?P<product_name>.+?)】\s*(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))$",
            "fields": ["product_name", "price"],
        },
        # 模式6：名称：规格 价格 （短格式，无功效）
        {
            "name": "short_mode_3",
            "pattern": r"^(?P<product_name>.+?)：(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+?)$",
            "fields": ["product_name", "spec", "price", "manufacturer"],
        },
        # 模式7：多行折行格式（长功效描述换行）
        {
            "name": "bracket_simple_2",
            "pattern": r"^【(?P<product_name>.+?)】\s*(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<indication>.+?)$",
            "fields": ["product_name", "price", "indication"],
        },
        # 模式8：【名称】 规格 价格 （短格式，无功效,厂家）
        {
            "name": "bracket_simple_3",
            "pattern": r"^【(?P<product_name>.+?)】\s*(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))$",
            "fields": ["product_name", "spec", "price"],
        },
        # 模式9：完整格式：名称：功效 价格
        {
            "name": "short_mode_4",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>.+?)\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))$",
            "fields": ["product_name", "indication", "price"],
        },
        # 模式10：短格式：名称：功效 价格 厂家（无规格）
        {
            "name": "short_mode_5",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>.+?)\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+?)$",
            "fields": ["product_name", "indication", "price", "manufacturer"],
        },
        # 模式11：【名称】 规格 价格 功效（短格式，无厂家）
        {
            "name": "bracket_simple_4",
            "pattern": r"^【(?P<product_name>.+?)】\s*(?P<spec>\d+(?:\.\d+)?(?:ml|支|片|瓶|粒|克|千克|g|kg|KG)/[支盒瓶袋])\s+(?P<price>\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<indication>.+?)$",
            "fields": ["product_name", "spec", "price", "indication"],
        },
        # 模式12：名称: 功效 多规格 价格 厂家
        {
            "name": "short_multi_spec",
            "pattern": r"^(?P<product_name>.+?)：(?P<indication>.+?)\s+(?P<spec_price_fragment>.\d+(?:\.\d+)?.*?/.*?\s+\d+(?:\.\d+)?元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒|克|千克|kg|KG))\s+(?P<manufacturer>.+?)$",
            "fields": [
                "product_name",
                "indication",
                "spec_price_fragment",
                "manufacturer",
            ],
            "multi_spec": True,  # 标记为多规格，需要二次细拆
        },
    ]

    # ========== 2. 可配置：标题/分类行识别规则 ==========
    # 命中以下规则则判定为分类标题，不作为产品处理
    HEADING_RULES = {
        "markdown_heading": r"^#{1,6}\s+",  # Markdown 标题 # ## ###
        "category_suffix": r".+(类|篇|目录|清单)：?$",  # XX类、XX篇、XX清单
        "no_price": lambda line: (
            not re.search(r"\d+元", line)
        ),  # 不含价格单位，肯定不是产品行
    }

    # 字段校验规则：用于判断抽取结果是否可信
    SPEC_UNITS = r"(?:ml|支|片|瓶|粒|盒|袋|g|KG|kg|克|千克)"
    SPEC_PATTERN = re.compile(rf"\d+{SPEC_UNITS}/{SPEC_UNITS}")
    REQUIRED_FIELDS = ["product_name", "price"]  # 必须有的字段
    PRICE_PATTERN = re.compile(r"\d+元/(?:\d+)?(?:ml|g|支|盒|瓶|袋|片|粒)")

    def extract(self, lines: list[str], default_category: str = "") -> list[dict]:
        """
        自动匹配最优模板抽取结构化数据
        :return: 抽取结果列表，每个结果带置信度
        """
        # lines = [line.strip() for line in text.split("\n") if line.strip()]
        results = []
        # 分类栈：按层级存储当前分类，如 ["药品篇", "抗体类"]
        current_categories = [default_category] if default_category else []

        for line in lines:
            # ========== 第一步：判断是不是标题/分类行 ==========
            if self._is_heading_line(line):
                # 是标题，更新分类栈
                self._update_category_stack(line, current_categories)
                continue
            # ========== 第二步：是产品行，尝试所有模板匹配 ==========
            best_result = None
            best_score = 0
            best_pattern = None

            # 遍历所有模板，取命中字段最多的结果
            for pattern_cfg in self.PATTERNS:
                match = re.match(pattern_cfg["pattern"], line)
                if not match:
                    continue

                extracted = match.groupdict()
                # 计算置信度：命中字段数 / 总字段数
                hit_fields = sum(1 for v in extracted.values() if v.strip())
                score = hit_fields / len(pattern_cfg["fields"])
                if score > best_score:
                    best_score = score
                    best_result = extracted
                    best_pattern = pattern_cfg["name"]
                    is_multi_spec = pattern_cfg.get("multi_spec", False)
            # 3. 多规格条目：二次细拆规格和价格
            if is_multi_spec and best_result:
                fragment = best_result.pop("spec_price_fragment", "")
                spec_list, price_list = self._split_spec_and_price(fragment)
                best_result["spec_list"] = spec_list
                best_result["price_list"] = price_list
                # 兼容原有单字段：取第一个规格/价格作为主值，全量用顿号拼接
                best_result["spec"] = "、".join(spec_list) if spec_list else ""
                best_result["price"] = "、".join(price_list) if price_list else ""
            # ========== 第三步：结果组装，自动填充分类 ==========
            # 结果后处理 + 质量校验
            if best_result and best_score >= 0.5:
                # 拼接分类路径，如 "药品篇 > 抗体类"
                category_path = " > ".join([c for c in current_categories if c])
                # 补充公共字段
                item = {
                    **best_result,
                    "category": category_path,
                    "category_list": current_categories.copy(),  # 结构化分类层级
                    "confidence": round(best_score, 2),
                    "extract_mode": "rule_" + best_pattern,
                    "raw_text": line,
                }
                # 基础格式校验
                if self._validate_result(item):
                    results.append(item)
                else:
                    # 校验不通过，标记为低置信度，留给上层模型处理
                    item["confidence"] = 0.3
                    item["need_upgrade"] = True
                    results.append(item)
            else:
                # 完全匹配不上，标记为升级
                results.append(
                    {
                        "raw_text": line,
                        "category": " > ".join(current_categories),
                        "confidence": 0,
                        "need_upgrade": True,
                    }
                )

        return results

    # ===================== 内部工具方法 =====================
    def _is_heading_line(self, line: str) -> bool:
        """判断一行是不是标题/分类行"""
        # 规则1：Markdown 标题开头
        if re.match(self.HEADING_RULES["markdown_heading"], line):
            return True
        # 规则2：分类后缀 + 不含价格
        # if re.match(self.HEADING_RULES["category_suffix"], line) and self.HEADING_RULES[
        #     "no_price"
        # ](line):
        #     return True
        # 规则3：纯分类描述，不含任何产品价格特征
        if self.HEADING_RULES["no_price"](line) and len(line) < 20:
            return True
        return False

    def _update_category_stack(self, line: str, stack: list[str]):
        """根据标题行更新分类栈"""
        # 去掉Markdown的#号，拿到纯标题文本
        clean_line = re.sub(r"^#{1,6}\s+", "", line).strip()
        # 去掉末尾的冒号
        clean_line = clean_line.rstrip("：:").strip()

        # 判断标题层级
        if line.startswith("#### "):
            # 四级标题：替换栈的第4位
            while len(stack) < 3:
                stack.append("")
            if len(stack) >= 4:
                stack[3] = clean_line
            else:
                stack.append(clean_line)
        elif line.startswith("### "):
            # 三级标题：替换栈的第3位
            while len(stack) < 2:
                stack.append("")
            if len(stack) >= 3:
                stack[2] = clean_line
                # 清空四级及以下
                del stack[3:]
            else:
                stack.append(clean_line)
        elif line.startswith("## "):
            # 二级标题：替换第2位，清空更深层级
            while len(stack) < 1:
                stack.append("")
            if len(stack) >= 2:
                stack[1] = clean_line
                # 清空三级及以下
                del stack[2:]
            else:
                stack.append(clean_line)
        elif line.startswith("# "):
            # 一级标题：重置整个栈
            stack.clear()
            stack.append(clean_line)
        else:
            # 普通分类行（如 "抗体类："），默认作为最后一级
            # 去掉末尾的冒号后追加/替换最后一级
            if stack:
                stack[-1] = clean_line
            else:
                stack.append(clean_line)

    def _split_spec_and_price(self, fragment: str) -> tuple[list[str], list[str]]:
        """
        从规格价格混合片段中，分别提取所有规格项、价格项
        :param fragment: 如 "20粒/瓶 10瓶/盒、15元/瓶"
        :return: (规格列表, 价格列表)
        """
        if not fragment:
            return [], []

        # 全局匹配所有规格项
        spec_list = self.SPEC_PATTERN.findall(fragment)
        # 全局匹配所有价格项
        price_list = self.PRICE_PATTERN.findall(fragment)

        # 去重并保留顺序
        spec_list = list(dict.fromkeys(spec_list))
        price_list = list(dict.fromkeys(price_list))

        return spec_list, price_list

    def _validate_result(self, item: dict) -> bool:
        """抽取结果基础校验，过滤明显错误的结果"""
        # 必填字段校验
        for field in self.REQUIRED_FIELDS:
            if not item.get(field, "").strip():
                return False
        # 价格格式校验
        if item.get("price") and not self.PRICE_PATTERN.match(item["price"]):
            return False
        return True

    def add_pattern(self, pattern_cfg: dict):
        """运行时动态新增模板，无需重启服务"""
        self.PATTERNS.append(pattern_cfg)
