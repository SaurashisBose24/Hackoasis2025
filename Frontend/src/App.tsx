import { useState } from 'react'
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom'
import About from './pages/About.tsx'

function App() {
  const [count, setCount] = useState(0)

  return (
    <>
       <Router>
      <Routes>
        
        <Route path="/" element={<About />} />
      </Routes>
    </Router>
    </>
  )
}

export default App
