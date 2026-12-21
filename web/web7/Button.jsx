function Button(props) {
    const {
        children,
        type = 'button',
        variant = 'primary',
        onClick,
        disabled = false,
    } = props;

    return (
        <button
            className={`button button--${variant}`}
            type={type}
            onClick={onClick}
            disabled={disabled}
        >
            {children}
        </button>
    );
}
