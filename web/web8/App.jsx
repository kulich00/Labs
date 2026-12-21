const { useState, useEffect } = React;
const storageKey = 'web8-product-search';

const initialProducts = [
    { id: 'luna', name: 'Лампа «Луна»', category: 'Освещение', price: 6490 },
    { id: 'duna', name: 'Кружка «Дюна»', category: 'Посуда', price: 1290 },
    { id: 'yantar', name: 'Ваза «Янтарь»', category: 'Декор', price: 2490 },
    { id: 'mokh', name: 'Плед «Мох»', category: 'Текстиль', price: 3790 },
    { id: 'dub', name: 'Поднос «Дуб»', category: 'Посуда', price: 1890 },
    { id: 'len', name: 'Подушка «Лён»', category: 'Текстиль', price: 2190 },
    { id: 'orbit', name: 'Лампа «Орбита»', category: 'Освещение', price: 5490 },
    { id: 'glina', name: 'Чаша «Глина»', category: 'Посуда', price: 1590 },
];

const formatPrice = new Intl.NumberFormat('ru-RU', {
    style: 'currency',
    currency: 'RUB',
    maximumFractionDigits: 0,
});

function SearchInput({ query, onQueryChange }) {
    return (
        <label className="search">
            Поиск по названию или категории
            <input
                type="search"
                value={query}
                onChange={event => onQueryChange(event.target.value)}
                placeholder="Например, лампа"
            />
        </label>
    );
}

function ProductList({ products }) {
    if (products.length === 0) {
        return <p>Товары не найдены.</p>;
    }

    return (
        <ul className="products" aria-label="Список товаров">
            {products.map(product => (
                <li className="product" key={product.id}>
                    <img src={`assets/${product.id}.jpg`} alt="" width="400" height="400" />
                    <div className="product-details">
                        <h2>{product.name}</h2>
                        <p>{product.category}</p>
                        <strong>{formatPrice.format(product.price)}</strong>
                    </div>
                </li>
            ))}
        </ul>
    );
}

function readSavedQuery() {
    try {
        return localStorage.getItem(storageKey) ?? '';
    } catch {
        return '';
    }
}

function App() {
    const [products] = useState(initialProducts);
    const [query, setQuery] = useState(readSavedQuery);

    useEffect(() => {
        try {
            localStorage.setItem(storageKey, query);
        }
        catch {
        }
    }, [query]);

    const searchText = query.trim().toLowerCase();
    const filteredProducts = products.filter(product =>
        product.name.toLowerCase().includes(searchText) ||
        product.category.toLowerCase().includes(searchText)
    );

    return (
        <main>
            <h1>Поиск товаров</h1>
            <SearchInput query={query} onQueryChange={setQuery} />
            <p className="count" role="status">Найдено: {filteredProducts.length}</p>
            <ProductList products={filteredProducts} />
        </main>
    );
}

ReactDOM.createRoot(document.querySelector('#root')).render(<App />);
