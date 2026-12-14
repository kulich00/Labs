function Card(props) {
    const { title, children } = props;

    return (
        <section className="card">
            <h2>{title}</h2>
            {children}
        </section>
    );
}
