from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime

# SQLite DB
DATABASE_URL = "sqlite:///./metadata.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# Metadata table
class DocumentMetadata(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    file_name = Column(String, index=True)
    file_size_kb = Column(Integer)
    upload_date = Column(DateTime, default=datetime.datetime.utcnow)
    num_chunks = Column(Integer)
    status = Column(String)

Base.metadata.create_all(bind=engine)
