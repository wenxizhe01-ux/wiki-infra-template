# Wiki Infra Template

<p align="center">
  <a href="#english">English</a> | <a href="#中文">中文</a>
</p>

<a id="english"></a>

## English

A starter kit for building a research wiki that can show its work.

[Read in Chinese](#中文)

### What It Helps With

- Keep evidence, claims, review packets, and validation records structured.
- Make wiki maintenance auditable with schemas, tests, and lightweight tools.
- Use synthetic examples to test the workflow without exposing private research
  content.

### Typical Flow

```text
source or observation
    -> evidence card
        -> claim card
            -> review / validation
                -> compiled wiki or project synthesis
```

### Minimum Check

```bash
python -m unittest discover -s tests -v
```

### Publishing Model

Reusable improvements normally flow from a private research wiki into this
public template through a public profile export:

```text
private research wiki --public profile export--> wiki-infra-template
```

The public profile audit is a private downstream publishing gate, not a
required check for a clean template clone.

Keep this template focused on public infrastructure, schemas, tests, and
synthetic examples. It is not a complete automated research system or a direct
processor for real scientific data.

<a id="中文"></a>

## 中文

一个用于构建“能说明结论从哪里来”的科研知识库起步模板。

[Read in English](#english)

### 它解决什么

- 结构化保存 evidence、claim、review packet 和 validation record。
- 用 schema、测试和轻量工具让 wiki 维护过程可审计。
- 用 synthetic examples 测试工作流，不暴露私有科研内容。

### 典型流程

```text
资料或观察记录
    -> evidence card
        -> claim card
            -> review / validation
                -> compiled wiki 或 project synthesis
```

### 最小检查

```bash
python -m unittest discover -s tests -v
```

### 发布模型

可复用改进通常通过 public profile export 从私有科研库发布到公开模板：

```text
private research wiki --public profile export--> wiki-infra-template
```

public profile audit 是私有下游发布 gate，不是干净克隆 template 后的必要检查。

本模板聚焦公开基础设施、schema、测试和 synthetic examples；它不是完整自动科研系统，
也不是直接处理真实科研数据的工具。
