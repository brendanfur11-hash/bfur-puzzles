function Header() {
  return (
    <header className="site-header">
      <a className="brand" href="/" aria-label="MeowDoku Solver home">
        <span className="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 32 32">
            <path d="M7.1 14.3 6.4 6.5c-.1-1 1-1.6 1.8-1l6.1 4.1a12 12 0 0 1 3.4 0l6.1-4.1c.8-.6 1.9 0 1.8 1l-.7 7.8a9.5 9.5 0 1 1-17.8 0Z" />
            <path className="brand-face" d="M12 17.2h.1m7.8 0h.1m-7 4.2c1.8 1.4 4.2 1.4 6 0" />
          </svg>
        </span>
        <span className="brand-name">meow<span>doku</span></span>
        <span className="brand-divider" />
        <span className="brand-product">SOLVER</span>
      </a>
      <div className="header-status">
        <span className="status-dot" />
        <span>PUZZLE STUDIO</span>
      </div>
    </header>
  )
}

export default Header
