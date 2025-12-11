# GitHub 仓库连接指南

本指南将帮助您将 C8 文件夹连接到 GitHub 仓库。

## 📋 前置准备

1. 确保已安装 Git
   ```bash
   git --version
   ```
   如果未安装，请访问 https://git-scm.com/downloads

2. 在 GitHub 上创建新仓库
   - 访问 https://github.com/new
   - 填写仓库名称（例如：rag-optimization）
   - 选择 Public 或 Private
   - **不要**勾选 "Initialize this repository with a README"（因为本地已有文件）
   - 点击 "Create repository"

## 🚀 连接步骤

### 方法一：从零开始初始化（推荐）

1. **打开终端/命令行，进入项目文件夹**
   ```bash
   cd /path/to/your/project  # 替换为您的项目路径
   ```

2. **初始化 Git 仓库**
   ```bash
   git init
   ```

3. **添加所有文件到暂存区**
   ```bash
   git add .
   ```

4. **提交文件**
   ```bash
   git commit -m "Initial commit: RAG问答系统优化版"
   ```

5. **添加远程仓库**
   ```bash
   git remote add origin https://github.com/你的用户名/你的仓库名.git
   ```
   例如：
   ```bash
   git remote add origin https://github.com/username/rag-optimization.git
   ```

6. **推送到 GitHub**
   ```bash
   git branch -M main
   git push -u origin main
   ```

### 方法二：如果 GitHub 仓库已存在文件

如果您的 GitHub 仓库已经有一些文件（比如 README），需要先拉取：

```bash
# 1. 初始化
git init

# 2. 添加远程仓库
git remote add origin https://github.com/你的用户名/你的仓库名.git

# 3. 拉取远程文件
git pull origin main --allow-unrelated-histories

# 4. 添加本地文件
git add .

# 5. 提交
git commit -m "Initial commit: RAG问答系统优化版"

# 6. 推送
git push -u origin main
```

## 🔐 身份验证

### 使用 HTTPS（需要 Personal Access Token）

1. 生成 Personal Access Token：
   - 访问 https://github.com/settings/tokens
   - 点击 "Generate new token (classic)"
   - 选择权限：至少勾选 `repo`
   - 生成并复制 token

2. 推送时使用 token 作为密码：
   ```bash
   git push -u origin main
   # Username: 你的GitHub用户名
   # Password: 粘贴你的Personal Access Token
   ```

### 使用 SSH（推荐，更安全）

1. **生成 SSH 密钥**（如果还没有）
   ```bash
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```
   按回车使用默认路径，可以设置密码或直接回车

2. **复制公钥**
   ```bash
   # Windows
   cat ~/.ssh/id_ed25519.pub
   # 或
   type %USERPROFILE%\.ssh\id_ed25519.pub
   ```

3. **添加到 GitHub**
   - 访问 https://github.com/settings/keys
   - 点击 "New SSH key"
   - 粘贴公钥内容
   - 保存

4. **使用 SSH URL 添加远程仓库**
   ```bash
   git remote set-url origin git@github.com:你的用户名/你的仓库名.git
   ```

## ✅ 验证连接

```bash
# 查看远程仓库配置
git remote -v

# 应该显示：
# origin  https://github.com/你的用户名/你的仓库名.git (fetch)
# origin  https://github.com/你的用户名/你的仓库名.git (push)
```

## 📤 后续更新代码

每次修改后，使用以下命令推送：

```bash
# 1. 查看修改状态
git status

# 2. 添加修改的文件
git add .

# 3. 提交
git commit -m "描述你的修改"

# 4. 推送到 GitHub
git push
```

## 🛠️ 常见问题

### 问题1：推送被拒绝
```
error: failed to push some refs to 'github.com:...'
```
**解决**：先拉取远程更改
```bash
git pull origin main --rebase
git push
```

### 问题2：需要配置用户信息
```bash
git config --global user.name "你的名字"
git config --global user.email "your_email@example.com"
```

### 问题3：忘记添加 .env 文件
`.env` 文件已在 `.gitignore` 中，不会被提交（这是正确的）。
确保 `.env.example` 已提交，用户可以根据它创建自己的 `.env`。

### 问题4：行尾符警告（LF/CRLF）
如果看到类似警告：
```
warning: in the working copy of '.env.example', LF will be replaced by CRLF
```

**这是正常的**，不会影响功能。项目已包含 `.gitattributes` 文件来统一管理行尾符：
- 文本文件（.py, .md, .txt 等）使用 LF（Unix 风格）
- Git 会自动处理跨平台转换

**解决方案**：
1. **推荐**：直接继续操作，警告可以忽略
2. 如果想消除警告，可以运行：
   ```bash
   git add .gitattributes
   git add --renormalize .
   git commit -m "Normalize line endings"
   ```

## 📝 检查清单

在推送前，确保：
- [ ] `.gitignore` 已正确配置
- [ ] `.gitattributes` 已添加（统一行尾符处理）
- [ ] `.env` 文件不会被提交（已在 .gitignore 中）
- [ ] `.env.example` 已提交
- [ ] `README.md` 已更新
- [ ] `requirements.txt` 完整
- [ ] 所有代码文件都在仓库中

## 🎉 完成！

连接成功后，您的代码就托管在 GitHub 上了。其他人可以通过以下方式使用：

```bash
git clone https://github.com/你的用户名/你的仓库名.git
cd 你的仓库名
```

---

**提示**：如果遇到任何问题，可以查看 Git 官方文档或 GitHub 帮助页面。

