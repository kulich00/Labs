function App() {
    const [message, setMessage] = React.useState('');
    const [name, setName] = React.useState('');
    const [email, setEmail] = React.useState('');
    const [preview, setPreview] = React.useState('');

    function showPreview(event) {
        event.preventDefault();
        setPreview(`${name.trim()} — ${email}`);
    }

    return (
        <main>
            <h1>Переиспользуемый UI-кит</h1>
            <div className="examples">
                <Card title="Кнопки">
                    <div className="button-row">
                        <Button onClick={() => setMessage('Нажата основная кнопка')}>
                            Основная
                        </Button>
                        <Button variant="secondary" onClick={() => setMessage('Нажата вторичная кнопка')}>
                            Вторичная
                        </Button>
                        <Button disabled>Недоступна</Button>
                    </div>
                    <p className="feedback" role="status">{message}</p>
                </Card>

                <Card title="Поля ввода">
                    <form onSubmit={showPreview}>
                        <Input label="Имя" value={name} onChange={event => setName(event.target.value)} required />
                        <Input label="Электронная почта" type="email" value={email} onChange={event => setEmail(event.target.value)} required />
                        <Button type="submit" disabled={!name.trim()}>Показать данные</Button>
                    </form>
                    <p className="feedback" role="status">{preview}</p>
                </Card>
            </div>
        </main>
    );
}

ReactDOM.createRoot(document.querySelector('#root')).render(<App />);
