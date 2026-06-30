# wiki-infra-template

<p align="center">
  <a href="#english">English</a> | <a href="#中文">中文</a>
</p>

<a id="english"></a>

## English

### Build a research wiki that can show its work

`wiki-infra-template` is a public starter kit for source-grounded research
wikis. It gives you the control-plane pieces for turning papers, notes,
experiments, claims, and review steps into a maintainable knowledge system:
schemas, validators, lightweight execution helpers, review utilities, and
synthetic examples.

[Read in Chinese](#中文)

### Why It Exists

Most research notes grow fast and lose their provenance even faster. A claim may
come from a paper figure, an experiment log, a private interpretation, or a
temporary hypothesis, but ordinary note folders rarely keep those layers
separate.

This template is for building a wiki where each important statement can keep a
trail:

- what source or observation supports it;
- whether it is fact, author interpretation, user interpretation, or open
  question;
- which schema or validation rule protects the record;
- which review step should run before the claim is reused.

### What You Get

**Evidence and claim structure**

Schemas and utilities for keeping extracted evidence, reusable claims, and review
packets machine-checkable instead of purely narrative.

**Validation-first maintenance**

Tests and validators that make wiki maintenance auditable: path checks, card
checks, language-safety checks, executor records, and supervisor decisions.

**Research workflow scaffolding**

Small control-plane tools that help separate collection, extraction, synthesis,
review, and publication preparation without forcing a single note-taking app or
model provider.

**Synthetic examples**

Fake examples and benchmark inputs that let you test the infrastructure without
shipping private research content.

### Typical Flow

```text
source or observation
    -> evidence card
        -> claim card
            -> review / validation
                -> compiled wiki or project synthesis
```

The template does not decide your science for you. It gives you the structure
to keep source support, interpretation, uncertainty, and reuse decisions visible
while the wiki grows.

### Minimum Check

For a clean clone, run:

```bash
python -m unittest discover -s tests -v
```

### Publishing Model

This repository is the public template layer. Private research work can use it
as a reusable infrastructure base, then publish improvements back only when
they are generic enough for the template.

Recommended direction:

```text
private research wiki --public profile export--> wiki-infra-template
```

The public profile audit is a gate for a private downstream repository before
it publishes reusable assets. It is not a required check for a clean clone of
this template.

To keep the public template reusable, exported changes should avoid private
research content, local paths, private Obsidian settings, real Evidence/Claim
cards, audit logs, drafts, and private Git history. The template should remain a
clean public base, not an automatic two-way mirror of a private vault.

### Scope

This is infrastructure for a source-grounded research wiki, not a complete
automated research system, not a complete model-routing system, and not a tool
that directly processes real scientific data by itself.

[Back to language switcher](#wiki-infra-template)

<a id="中文"></a>

## 中文

### 构建一个能说明“结论从哪里来”的科研知识库

`wiki-infra-template` 是 source-grounded research wiki 的公开起步模板。它提供
把论文、笔记、实验、claim 和 review 步骤组织成可维护知识系统所需的控制面组件：
schema、validator、轻量 execution helper、review utility 和 synthetic example。

[Read in English](#english)

### 为什么需要它

大多数科研笔记增长很快，但来源链条丢得更快。一个判断可能来自论文图、实验记录、
个人解释或临时假设，普通文件夹很难长期区分这些层次。

这个模板服务于一种更稳的 wiki 工作方式：

- 重要陈述能追到来源或观察记录；
- fact、author interpretation、user interpretation 和 open question 能分层保存；
- 记录有 schema 或 validation rule 约束；
- claim 在复用前能经过明确 review 步骤。

### 你会得到什么

**Evidence / Claim 结构**

用 schema 和工具把 evidence、claim、review packet 变成可机器检查的对象，而不是只
靠自然语言描述。

**Validation-first 维护方式**

通过测试和 validator 让 wiki 维护过程可审计：路径检查、card 检查、语言安全检查、
executor record 和 supervisor decision。

**科研工作流脚手架**

用轻量控制面工具分开 collection、extraction、synthesis、review 和 publication
preparation，同时不绑定某一个笔记软件或模型供应商。

**Synthetic examples**

使用虚构示例和 benchmark 输入验证基础设施，不需要携带私有科研内容。

### 典型流程

```text
资料或观察记录
    -> evidence card
        -> claim card
            -> review / validation
                -> compiled wiki 或 project synthesis
```

模板不会替你做科学判断。它提供的是结构：当 wiki 增长时，source support、
interpretation、uncertainty 和 reuse decision 仍然保持可见。

### 最小检查

干净克隆后运行：

```bash
python -m unittest discover -s tests -v
```

### 发布模型

本仓库是公开模板层。私有科研工作可以把它作为可复用基础设施起点；只有足够通用的
基础设施或方法改进，才适合发布回模板层。

推荐方向：

```text
private research wiki --public profile export--> wiki-infra-template
```

public profile audit 是私有下游仓库发布可复用资产前的 gate；对于干净克隆的
template 仓库，它不是必要检查。

为了保持模板可复用，导出的改动应避开私有科研内容、本机路径、私有 Obsidian 设置、
真实 Evidence/Claim Card、审计日志、草稿和 private Git history。template 应保持为
干净的公开基础设施，而不是 private vault 的自动双向镜像。

### 能力边界

这是 source-grounded research wiki 的基础设施模板，不是完整自动科研系统，不是完整
模型路由系统，也不是单独直接处理真实科研数据的工具。

[返回语言切换](#wiki-infra-template)
