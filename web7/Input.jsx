function Input(props) {
    const { label, type = 'text', value, onChange, required = false } = props;

    return (
        <label className="field">
            <span>{label}</span>
            <input
                type={type}
                value={value}
                onChange={onChange}
                required={required}
            />
        </label>
    );
}
