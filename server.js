const express = require('express');
const path = require('path');
const imageRoutes = require('./src/routes/imageRoutes');
const packRoutes = require('./src/routes/packRoutes');

const app = express();
const PORT = parseInt(process.env.PORT || '8080', 10);
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

app.use(express.json({ limit: '80mb' }));
app.use(express.static(path.join(__dirname, 'public')));

app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', time: new Date().toISOString() });
});

app.use('/api', imageRoutes);
app.use('/api', packRoutes);

app.listen(PORT, HOST, () => {
  console.log(`Persona Studio ready at http://localhost:${PORT}`);
});
