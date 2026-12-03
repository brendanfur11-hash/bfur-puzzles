function Header() {
  return (
    <header className="site-header">
      <a className="brand" href="/" aria-label="MeowDoku Solver home">
        <span className="brand-mark" aria-hidden="true">
          <img src="/cat.png" alt="" />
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
