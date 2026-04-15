import styles from "./styles.module.css";

const Navbar = () => {
  return (
    <header className={styles.navbar}>
      <div className={styles.brand}>
        <span className={styles.logo} />
        <span>X Sentiment Analysis</span>
      </div>
      <button className={styles.cta} onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>
        Analyze Now
      </button>
    </header>
  );
};

export default Navbar;
