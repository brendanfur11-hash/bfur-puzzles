interface HeaderProps {
  onHome: () => void
}

function Header({ onHome }: HeaderProps) {
  return (
    <header className="site-header">
      <a
        className="brand"
        href="/"
        aria-label="BFur Puzzles home"
        onClick={(event) => {
          event.preventDefault()
          onHome()
        }}
      >
        <span className="brand-mark brand-mark--letters" aria-hidden="true">BF</span>
        <span className="brand-name">BFur <span>Puzzles</span></span>
        <span className="brand-divider" />
        <span className="brand-product">PUZZLES</span>
      </a>
      <div className="header-status">
        <span className="status-dot" />
        <span>BFur Puzzles</span>
      </div>
    </header>
  )
}

export default Header
