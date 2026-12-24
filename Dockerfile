FROM archlinux:latest

# Install development tools, OpenSSH, and Zsh
RUN pacman -Syu --noconfirm && \
    pacman -S --needed --noconfirm \
      base-devel \
      git \
      python \
      python-pip \
      rust \
      cargo \
      curl \
      wget \
      openssh \
      ollama \
      typst \
      opencode \
      fastfetch \
      zsh \
      zsh-autosuggestions \
      zsh-syntax-highlighting \
      zsh-completions \
      zsh-history-substring-search && \
    pacman -Scc --noconfirm

# Create development user
RUN useradd -m -s /bin/zsh opencode

USER opencode
WORKDIR /home/opencode

# Configure Ollama connection
ENV OLLAMA_HOST=http://host.docker.internal:11434

# Install Oh My Zsh
RUN sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" "" --unattended

# Configure Oh My Zsh plugins
RUN sed -i 's/^plugins=(git)$/plugins=(git sudo)/' ~/.zshrc && \
    cat >> ~/.zshrc <<'EOF'

# Zsh extensions
source /usr/share/zsh/plugins/zsh-autosuggestions/zsh-autosuggestions.zsh
source /usr/share/zsh/plugins/zsh-syntax-highlighting/zsh-syntax-highlighting.zsh
source /usr/share/zsh/plugins/zsh-history-substring-search/zsh-history-substring-search.zsh

# Completion system
autoload -Uz compinit
compinit
EOF

# Start Zsh
CMD ["/bin/zsh"]